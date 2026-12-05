import sys, time
import numpy as np, pandas as pd, torch, pickle
sys.path.insert(0, "/auto/globalscratch/users/r/g/rgouvea/modnet-pt")
from modnet_pt.estimator import MODNetRegressor

cache = "/auto/globalscratch/users/r/g/rgouvea/modnet-nutshell-compute/bench_ga/cache/matbench_steels.pkl"
with open(cache, "rb") as f:
    d = pickle.load(f)
X, y = d["X"], d["y"]
print("steels:", X.shape, "target cols:", list(y.columns), flush=True)

for device, dtype in (("cpu", "float64"), ("cuda", "float64"), ("cuda", "float32")):
    est = MODNetRegressor(
        search="ga", max_evals=30, size_pop=6, num_generations=3,
        refit=2, random_state=0, device=device, dtype=dtype,
    )
    t0 = time.time()
    est.fit(X, y)
    dt = time.time() - t0
    net = est.network_
    dev = next(net.parameters()).device
    dtp = next(net.parameters()).dtype
    memb_devs = {str(next(m.network_.parameters()).device) for m in est.ensemble_}
    pred = est.predict(X.iloc[:5])
    print(f"{device}/{dtype}: {dt:.1f}s net={dev}/{dtp} members={memb_devs} pred0={pred.iloc[0,0]:.1f}", flush=True)
print("GA GPU SMOKE PASSED", flush=True)
