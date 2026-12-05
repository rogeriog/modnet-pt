import sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, "/auto/globalscratch/users/r/g/rgouvea/modnet-pt")

# raw matmul+backward microbench: fp64 vs fp32, sized like a big MODNet fit step
for dt in (torch.float64, torch.float32):
    torch.manual_seed(0)
    dev = "cuda"
    layers = []
    dims = [200, 512, 256, 128, 128, 1]
    mods = torch.nn.ModuleList()
    for i in range(len(dims)-1):
        lin = torch.nn.Linear(dims[i], dims[i+1], dtype=dt).to(dev)
        mods.append(lin)
    x = torch.randn(2048, 200, dtype=dt, device=dev)
    y = torch.randn(2048, 1, dtype=dt, device=dev)
    opt = torch.optim.Adam(mods.parameters())
    lossf = torch.nn.MSELoss()
    for _ in range(3):  # warmup
        opt.zero_grad(); h = x
        for m in mods[:-1]: h = torch.relu(m(h))
        out = mods[-1](h); l = lossf(out, y); l.backward(); opt.step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50):
        opt.zero_grad(); h = x
        for m in mods[:-1]: h = torch.relu(m(h))
        out = mods[-1](h); l = lossf(out, y); l.backward(); opt.step()
    torch.cuda.synchronize()
    print(f"{dt}: {(time.time()-t0)/50*1000:.2f} ms/step (bs=2048, 512-256-128 net)", flush=True)

# CPU fp64 reference for same step
dev="cpu"; dt=torch.float64
mods = torch.nn.ModuleList([torch.nn.Linear(a,b,dtype=dt).to(dev) for a,b in zip([200,512,256,128,128],[512,256,128,128,1])])
x = torch.randn(2048,200,dtype=dt); y = torch.randn(2048,1,dtype=dt)
opt = torch.optim.Adam(mods.parameters()); lossf=torch.nn.MSELoss()
for _ in range(3): opt.zero_grad(); h=x
t0=time.time()
for _ in range(50):
    opt.zero_grad(); h=x
    for m in mods[:-1]: h = torch.relu(m(h))
    out = mods[-1](h); l=lossf(out,y); l.backward(); opt.step()
print(f"cpu fp64: {(time.time()-t0)/50*1000:.2f} ms/step", flush=True)
