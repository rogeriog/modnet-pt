# How to run modnet-pt efficiently — measured operational guidance

All numbers measured on manneback (Dec 2025), torch 2.7.1, fp64 unless noted.
Probes live in `tests/gpu_*.py` and `modnet-nutshell-compute/bench_ga/thread_probe*.py`.

## TL;DR

| Workload | Where | Threads | dtype/device | Why |
|---|---|---|---|---|
| GA hyperparameter search (any dataset) | keira CPU | **OMP=2–4, no more** | fp64/cpu | small fits gain nothing past 2 threads |
| Single fit / small data (≤5k rows) | keira CPU | 2–4 | fp64/cpu | thread-flat, GPU launch-bound |
| Training on large data (≥50k rows, big nets) | gpu partition | 8 | **cuda + fp32** | measured 9.3× over CPU |
| Feature selection (FRR/NMI) | CPU, `n_jobs` workers | 1–2 per worker | — | process-parallel, not thread |

## Evidence

### Thread scaling is flat for MODNet-sized fits

Fixed workload (500×170 input, 160-80-40 net, bs64, 100 epochs), uncontended
IceLake node, wall time vs `torch.set_num_threads`:

| threads | small fit | big fit (5000×300, 512-256-128, bs256, 15 ep) |
|---|---|---|
| 1 | 2.97s | — |
| 2 | 2.56s | — |
| 4 | 2.72s | 3.66s |
| 8 | 2.55s | 2.81s |
| 16 | 2.67s | 2.79s |

- Small fits: **zero scaling, 1→16 threads**. MODNet matmuls are tiny; extra
  threads only add sync overhead (and OMP spin-wait burns CPU time while
  doing nothing — inflates `user` time without shortening wall time).
- Even big-winner-sized fits saturate at 8 (4→8 gives 1.3×, 8→16 nothing).
- **Consequence**: never allocate more than 4 cpus per serial GA-search task;
  8 is already waste, 16 pure loss. The first nested-benchmark submission used
  OMP=8/cpus=8 — measured 1.7× slower per task than the same work at OMP=4 on
  uncontended hardware.

### GPU: when it pays and when it doesn't

Measured on A10 (`tests/gpu_device_test.py`, `gpu_dtype_probe.py`):

| config | 30k rows, 512-256-128 net, bs2048, 30 epochs |
|---|---|
| cpu fp64 | 6.5s |
| cuda fp64 | 4.3s (1.5×) |
| **cuda fp32** | **0.7s (9.3×)** |

- **fp64 cripples GPUs**: A10 FP64 throughput is ~1/60 of FP32. `dtype="auto"`
  (the default) therefore resolves to fp32 on CUDA (with a user warning) and
  fp64 on CPU. fp64-CUDA and fp64-CPU predictions agree to ~1e-13.
- GPU utilization saturates (89–94%) only at large batches (≥2048). At the
  small batch sizes GA winners typically pick (32–256), utilization is
  moderate and speedup marginal — tiny models are kernel-launch-bound.
- End-to-end GA search on small data (steels, n=312): cpu 74s vs cuda-fp32
  65s vs cuda-fp64 79s — **GPU gains nothing for GA fitness evals**. Use it
  for the final large-data training/refit, not the search.

### manneback-specific

- keira nodes are EPYC Milan 7763: 256 "cpus" = **128 physical cores × SMT-2**.
  SLURM `--cpus-per-task=8` may land on hyperthread siblings = 4 physical
  cores, and packed nodes (CPULoad 254 observed) mean sibling+neighbor
  contention. The gpu-partition IceLake nodes are 3.1GHz vs Milan 2.45GHz —
  per-core speed differs even before contention.
- `gpuqos` caps at 2 concurrent GPU jobs per user; `preemptible` QoS allows
  30 (jobs must be resumable per unit of work).
- **`--hint=nomultithread` is the single biggest lever on keira** (probes
  11670739/11670740, identical 8-thread big-fit workload on packed nodes):
  default allocation 40-60s vs nomultithread 6-7s — **6-10x faster**.
  Default cpu allocation lands threads on hyperthread siblings of already
  busy cores; nomultithread guarantees whole physical cores. The first
  nested-benchmark arrays lost ~20 tasks to timeout because of this.
  Even nomultithread keira (6-7s) stays ~2.3x slower than uncontended
  IceLake (2.8s) — packed-node memory bandwidth — so keep it in mind when
  extrapolating walltimes across partitions.

## Recommended SLURM templates

GA search array task (serial fits, the common case):

```bash
#SBATCH -p keira
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=8G
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
```

(`--hint=nomultithread` costs packing density but is 6-10x faster per task
on packed nodes — always worth it for walltime-bound work; see evidence.)

Final training on large data:

```bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# device="cuda", dtype="auto" (-> fp32 + warning) in the estimator
```
