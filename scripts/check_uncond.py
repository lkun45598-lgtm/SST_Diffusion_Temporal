"""Regression checks for data, temporal mixing, EDM and masked Heun."""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.uncond_dataset import LLCUnconditionalDataset
from training.uncond_edm import build_uncond_model, uncond_edm_loss, uncond_heun_sample


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True)
    p.add_argument('--config',default='configs/model/uncond_edm.yaml')
    a=p.parse_args()
    torch.set_num_threads(2)
    data=LLCUnconditionalDataset(a.manifest,length=8)
    for split in ('train','val','test'):
        ds=LLCUnconditionalDataset(a.manifest,split=split,length=8)
        for i in range(8):
            b=ds[i]
            assert b['x'].shape==(ds.frames,1,256,256)
            assert torch.isfinite(b['x']).all() and torch.equal(b['E'][0],b['E'][-1])
            assert (b['x'][b['E']==0]==0).all()
            assert np.datetime64(b['time_end'])-np.datetime64(b['time_start'])==np.timedelta64(ds.span-1,'h')
            assert torch.equal(b['x'],ds[i]['x'])
    print('T1 dataset PASS',flush=True)
    cfg=yaml.safe_load(Path(a.config).read_text())
    if cfg.get('temporal',{}).get('kind') == 'multiscale':
        from training.spatiotemporal import SpatiotemporalAdapter
        from training.temporal import TemporalContext
        context=TemporalContext()
        context.set(2,data.frames)
        adapter=SpatiotemporalAdapter(16,context,attention=True)
        features=torch.randn(2*data.frames,16,2,2,requires_grad=True)
        initial=adapter(features)
        assert torch.equal(initial,features)
        (initial*torch.randn_like(initial)).sum().backward()
        assert adapter.conv2.weight.grad.abs().max()>0
        assert adapter.out_projection.weight.grad.abs().max()>0
        with torch.no_grad():
            adapter.out_projection.weight.normal_(0,.02)
        original=adapter(features).detach()
        perturbed=features.detach().clone()
        perturbed[0,0,0,0]+=1
        effect=(adapter(perturbed)-original).detach()
        assert effect[data.frames-1].abs().max()>1e-7
        assert effect[data.frames:].abs().max()==0
        print('Zero-output branch gradients and isolated long-range attention PASS',flush=True)
    torch.manual_seed(912)
    net=build_uncond_model(cfg,1,small=True).eval()
    x=torch.randn(2,data.frames,1,16,16)
    E=torch.ones_like(x)
    E[:,:,:,:,:3]=0
    x*=E
    sigma=torch.tensor([.1,2.])
    y=net(x,sigma,E)
    assert y.shape==x.shape
    assert torch.allclose(net(x,torch.tensor(1e-8),E),x,atol=1e-5)
    # Nonzero output projection makes temporal-path perturbations observable.
    with torch.no_grad():
        for name,parameter in net.named_parameters():
            if 'out_conv.weight' in name:
                parameter.normal_(0,.02)
    before=net(x,sigma,E).detach()
    zero=copy.deepcopy(net)
    # Zero initialized adapters must equal the same spatial network with hooks removed.
    for module in zero.model.modules():
        module._forward_hooks.clear()
    assert torch.allclose(before,zero(x,sigma,E),atol=1e-6)
    with torch.no_grad():
        for name,parameter in net.named_parameters():
            if 'temporal.conv2.weight' in name or 'temporal.out_projection.weight' in name:
                parameter.normal_(0,.02)
    base=net(x,sigma,E).detach()
    changed=x.clone()
    changed[0,6]+=E[0,6]*.7
    diff=(net(changed,sigma,E)-base).detach()
    assert diff[0,5].abs().max()>1e-7
    assert diff[1].abs().max()<1e-6
    if cfg.get('temporal',{}).get('kind') == 'multiscale':
        far=x.clone()
        far[0,0]+=E[0,0]*.7
        far_delta=(net(far,sigma,E)-base).detach()
        assert far_delta[0,-1].abs().max()>1e-7
        reversed_output=net(x.flip(1),sigma,E.flip(1)).flip(1)
        assert (reversed_output-base).abs().max()>1e-6
        print('Long-range temporal attention and frame order PASS',flush=True)
    net.train()
    n,d,_=uncond_edm_loss(net,x,E)
    (n/d).backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters())
    torch.optim.Adam(net.parameters(),lr=1e-4).step()
    print('T2 temporal and EDM PASS',flush=True)
    # Different ocean coverage must produce the same gradient when split into microbatches.
    net.eval()
    mask=E.clone()
    mask[1,:,:,:,8:]=0
    target=x*mask
    fixed_noise=torch.randn_like(target)
    net.zero_grad(set_to_none=True)
    n,d,_=uncond_edm_loss(net,target,mask,sigma=sigma,noise=fixed_noise)
    (n/d).backward()
    reference={name:v.grad.clone() for name,v in net.named_parameters()}
    net.zero_grad(set_to_none=True)
    for i in range(2):
        n,_,_=uncond_edm_loss(net,target[i:i+1],mask[i:i+1],sigma=sigma[i:i+1],noise=fixed_noise[i:i+1])
        (n/d).backward()
    for name,v in net.named_parameters():
        assert torch.allclose(v.grad,reference[name],atol=3e-5,rtol=3e-4),name
    print('Gradient accumulation pixel normalization PASS',flush=True)
    # Chunking only spatial work must preserve temporal output and gradients.
    from training.frame_checkpoint import enable_frame_checkpoint
    chunked=copy.deepcopy(net)
    enable_frame_checkpoint(chunked,4)
    net.zero_grad(set_to_none=True)
    chunked.zero_grad(set_to_none=True)
    direct=net(x,sigma,E)
    split=chunked(x,sigma,E)
    assert torch.allclose(direct,split,atol=3e-5,rtol=3e-4)
    direct.square().mean().backward()
    split.square().mean().backward()
    for (name,parameter),(other_name,other) in zip(net.named_parameters(),chunked.named_parameters()):
        assert name==other_name
        assert torch.allclose(parameter.grad,other.grad,atol=3e-5,rtol=3e-4),name
    print('Spatial frame chunking preserves temporal output and gradients PASS',flush=True)
    net.eval()
    def domain_check(module,args):
        state,_,mask=args[:3]
        assert (state[mask==0]==0).all()
    handle=net.register_forward_pre_hook(domain_check)
    generated=uncond_heun_sample(net,E[:1],steps=3,seed=48)
    assert torch.equal(generated,uncond_heun_sample(net,E[:1],steps=3,seed=48))
    assert generated.shape==(1,data.frames,1,16,16) and torch.isfinite(generated).all()
    assert (generated[E[:1]==0]==0).all()
    handle.remove()
    print('T3 sampling PASS',flush=True)


if __name__=='__main__':
    main()
