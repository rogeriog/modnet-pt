import sys, warnings
import numpy as np, pandas as pd, torch
sys.path.insert(0, "/auto/globalscratch/users/r/g/rgouvea/modnet-pt")
from modnet_pt.estimator import MODNetRegressor

rng = np.random.default_rng(0)
X = pd.DataFrame(rng.normal(size=(500, 30)), columns=[f"f{i}" for i in range(30)])
y = pd.DataFrame({"y": X["f0"] * 2})

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    est = MODNetRegressor(n_feat=20, epochs=5, random_state=0, device="cuda").fit(X, y)
    dt = next(est.network_.parameters()).dtype
    msgs = [str(x.message) for x in w if "float32" in str(x.message)]
print("cuda auto dtype:", dt, "| warning shown:", len(msgs) > 0)
assert dt == torch.float32 and msgs, "auto should pick fp32 on cuda and warn"

est64 = MODNetRegressor(n_feat=20, epochs=5, random_state=0, device="cuda", dtype="float64").fit(X, y)
print("cuda explicit fp64:", next(est64.network_.parameters()).dtype)
assert next(est64.network_.parameters()).dtype == torch.float64
print("AUTO DTYPE CHECK PASSED")
