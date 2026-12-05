import sys, time, subprocess, threading
import numpy as np, pandas as pd, torch
sys.path.insert(0, "/auto/globalscratch/users/r/g/rgouvea/modnet-pt")
from modnet_pt.estimator import MODNetRegressor

results = {}
state = {"stop": False, "samples": []}
def poll():
    while not state["stop"]:
        out = subprocess.run(["nvidia-smi","--query-gpu=utilization.gpu,power.draw","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout.strip()
        state["samples"].append(out)
        time.sleep(0.5)

rng = np.random.default_rng(0)
n, p = 30000, 300
Xb = pd.DataFrame(rng.normal(size=(n,p)), columns=[f"g{i}" for i in range(p)])
yb = pd.DataFrame({"y": Xb["g0"]*3 + np.cos(Xb["g2"]*3)})

print("device:", torch.cuda.get_device_name(0), flush=True)
for bs in (256, 2048):
    state["samples"] = []; state["stop"] = False
    t = threading.Thread(target=poll); t.start()
    est = MODNetRegressor(n_feat=200, num_neurons=([512],[256],[128],[128]),
        epochs=20, batch_size=bs, lr=1e-3, loss="mse", random_state=0, device="cuda")
    t0=time.time(); est.fit(Xb, yb); dt = time.time()-t0
    state["stop"] = True; t.join()
    print(f"cuda bs={bs}: {dt:.1f}s  util/pwr samples: {state['samples']}", flush=True)
print("done", flush=True)
