import sys, os, importlib.util, numpy as np, torch
ROOT="/mnt/disk_x/lz/SST_Data"; sys.path.insert(0,ROOT)
from training.cond_edm import build_model
from training.dataset import SSTDataset
sp=importlib.util.spec_from_file_location("tr",ROOT+"/train.py"); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
ck=torch.load(sys.argv[1],map_location="cpu",weights_only=False)
net,_=build_model(img_resolution=256); net.load_state_dict({**net.state_dict(),**(ck.get("ema") or ck["model"])},strict=False); net=net.cuda().eval()
ds=SSTDataset("mur",patch=256,frames=1,length=10**6,seed=20261205)
b={k:(v[None] if torch.is_tensor(v) else v) for k,v in ds[0].items()}
x,cond,L=(t.cuda() for t in m.make_cond(b))
print("cond 通道均值/std:",[(round(float(cond[:,i].mean()),3),round(float(cond[:,i].std()),3)) for i in range(3)],"L占比",float(L.mean()))
steps,rho,smax,smin=32,7.0,80.0,0.002
i_=torch.arange(steps,dtype=torch.float64)
t=((smax**(1/rho)+i_/(steps-1)*(smin**(1/rho)-smax**(1/rho)))**rho); t=torch.cat([t,t.new_zeros(1)]).float().cuda()
g=torch.Generator(device="cuda").manual_seed(1000)
xs=torch.randn(x.shape,generator=g,device="cuda")*smax
def rm(a,reg): return float((((a-x)**2)*reg).sum().div(reg.sum()).sqrt())
print("step  sigma_cur   D(x)误差(L区,归一化)   x误差(L区)   x的std")
with torch.no_grad():
  for i in range(steps):
    tc,tn=t[i],t[i+1]
    D=net(xs,tc.expand(1),cond); d=(xs-D)/tc; xn=xs+(tn-tc)*d
    if tn>0: D2=net(xn,tn.expand(1),cond); xn=xs+(tn-tc)*0.5*(d+(xn-D2)/tn)
    if i%3==0 or i>=steps-3: print(f"{i:3d} {float(tc):10.4f} {rm(D,L):12.4f} {rm(xn,L):12.4f} {float(xn.std()):10.3f}")
    xs=xn
print("最终 L区 RMSE(归一化):",rm(xs,L)," 观测区 RMSE:",rm(xs,1-L))
