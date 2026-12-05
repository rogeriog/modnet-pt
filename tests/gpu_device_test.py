"""GPU correctness + saturation test for modnet-pt device support.

Run on a GPU node:
  python gpu_device_test.py
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/auto/globalscratch/users/r/g/rgouvea/modnet-pt")
from modnet_pt.estimator import MODNetRegressor

print("torch", torch.__version__, "cuda avail:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

rng = np.random.default_rng(0)
n, p = 4000, 150
X = pd.DataFrame(
    rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)]
)
y = pd.DataFrame({"y": (X["f0"] * 2 + np.sin(X["f1"] * 5)
                        + rng.normal(0, 0.1, n)).values})


def fit_one(device, epochs=100, n_feat=100, dtype="float64"):
    est = MODNetRegressor(
        n_feat=n_feat, num_neurons=([256], [128], [64], [64]),
        epochs=epochs, batch_size=128, lr=1e-3, loss="mse",
        patience=0, random_state=0, device=device, dtype=dtype,
    )
    t0 = time.time()
    est.fit(X, y)
    return est, time.time() - t0


# --- correctness: same seed, CPU vs CUDA ---
print("\n== correctness ==")
cpu_est, t_cpu = fit_one("cpu")
cuda_est, t_cuda = fit_one("cuda")

dev_cpu = next(cpu_est.network_.parameters()).device
dev_cuda = next(cuda_est.network_.parameters()).device
print("cpu net device:", dev_cpu, "| cuda net device:", dev_cuda)
assert dev_cpu.type == "cpu"
assert dev_cuda.type == "cuda"

Xte = X.iloc[:200]
pc = cpu_est.predict(Xte)["y"].to_numpy()
pg = cuda_est.predict(Xte)["y"].to_numpy()
diff = np.abs(pc - pg)
print(f"pred diff: max={diff.max():.3e} mean={diff.mean():.3e}")
assert diff.max() < 1e-3, "CPU/GPU predictions diverge beyond tolerance"
print(f"single fit time: cpu {t_cpu:.1f}s vs cuda {t_cuda:.1f}s "
      f"({t_cpu/t_cuda:.1f}x)")

# --- dtype=float32: CUDA vs CPU-fp64 agreement + speed ---
print("\n== dtype=float32 ==")
c32, t_c32 = fit_one("cuda", dtype="float32")
dt32 = next(c32.network_.parameters()).dtype
print("cuda fp32 net dtype:", dt32)
assert dt32 == torch.float32
p32 = c32.predict(Xte)["y"].to_numpy()
d32 = np.abs(p32 - pc)
print(f"fp32-cuda vs fp64-cpu pred diff: max={d32.max():.3e} mean={d32.mean():.3e}")
print(f"fit time cuda fp32: {t_c32:.1f}s vs cuda fp64 {t_cuda:.1f}s ({t_cuda/t_c32:.1f}x) vs cpu fp64 {t_cpu:.1f}s ({t_cpu/t_c32:.1f}x)")
# fp32 accumulation noise: tolerance is loose, the point is same-ballpark predictions
assert d32.max() < 0.5, "fp32 predictions diverge from fp64 reference"

# --- saturation: bigger model, more rows ---
print("\n== saturation benchmark ==")
Xb = pd.DataFrame(
    rng.normal(size=(30000, 300)), columns=[f"g{i}" for i in range(300)]
)
yb = pd.DataFrame({"y": Xb["g0"] * 3 + np.cos(Xb["g2"] * 3)})
for device, dtype in (("cpu", "float64"), ("cuda", "float64"), ("cuda", "float32")):
    est = MODNetRegressor(
        n_feat=200, num_neurons=([512], [256], [128], [128]),
        epochs=30, batch_size=2048, lr=1e-3, loss="mse",
        random_state=0, device=device, dtype=dtype,
    )
    t0 = time.time()
    est.fit(Xb, yb)
    print(f"{device}/{dtype}: {time.time()-t0:.1f}s for 30 epochs "
          f"(30k rows, 512-256-128, bs=2048)")

if torch.cuda.is_available():
    print("\nGPU mem allocated:",
          torch.cuda.memory_allocated() / 1e6, "MB")
    print("GPU util should be visible via nvidia-smi during saturation fit")

# --- classifier smoke ---
print("\n== classifier smoke ==")
from modnet_pt.estimator import MODNetClassifier
yc = pd.DataFrame({"y": (yb["y"] > yb["y"].median()).astype(int)})
clf = MODNetClassifier(
    n_feat=50, num_neurons=([64], [32], [16], [16]), epochs=10,
    random_state=0, device="cuda",
).fit(Xb.iloc[:2000], yc.iloc[:2000])
dev = next(clf.network_.parameters()).device
print("clf net device:", dev)
assert dev.type == "cuda"
print("clf predict_proba ok:",
      clf.predict_proba(Xb.iloc[:5]).shape)

# --- save/load round trip on cuda ---
print("\n== save/load ==")
import tempfile, os
with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
    path = f.name
cuda_est.save(path)
est2 = MODNetRegressor.load(path)
p2 = est2.predict(Xte)["y"].to_numpy()
d = np.abs(p2 - pg).max()
print(f"save/load roundtrip diff: {d:.3e}")
assert d < 1e-8
os.unlink(path)
print("\nALL GPU TESTS PASSED")
