"""Frozen-checkpoint attribution: prior denoising, integration, and guidance balance.

No optimizer, backward into weights, training configuration writes, or checkpoint
updates. Two fixed validation patches localize causes before another full field.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.infer_uncond_posterior import load_window,build_terms
from training.uncond_edm import build_uncond_model
from training.uncond_posterior import enable_posterior_checkpoint,posterior_heun_sample

TRAIN_FILES=['train_uncond.py','training/uncond_edm.py','training/uncond_dataset.py',
             'training/spatiotemporal.py']


def snapshot():
    state=ROOT/'outputs/experiments/20261210_uncond24_autotune/state.json'
    training={}
    if state.exists():
        s=json.loads(state.read_text())
        training={k:s.get(k) for k in ['phase','active_pid','winner_step','deadline']}
    return dict(time=time.time(),training=training,
        hashes={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in TRAIN_FILES})


def save(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False))
    os.replace(temp,path)


def measure(pred,truth,case):
    E=case['E'].astype(bool)
    cloud=E&~case['valid'][-1]
    mask=case['valid'][-1]
    den=gaussian_filter(E.astype('f4'),2).clip(1e-6)
    hp=pred-gaussian_filter(np.where(E,pred,0),2)/den
    ht=truth-gaussian_filter(np.where(E,truth,0),2)/den
    return dict(ocean_rmse=float(np.sqrt(np.square(pred[E]-truth[E]).mean())),
        cloud_rmse=float(np.sqrt(np.square(pred[cloud]-truth[cloud]).mean())) if cloud.any() else None,
        ocean_bias=float((pred[E]-truth[E]).mean()),
        observed_rmse=float(np.sqrt(np.square(pred[mask]-case['observed'][-1][mask]).mean())) if mask.any() else None,
        hp_rmse=float(np.sqrt(np.square(hp[E]-ht[E]).mean())),
        hp_correlation=float(np.corrcoef(hp[E],ht[E])[0,1]),
        range=[float(pred[E].min()),float(pred[E].max())])


def report(out,records):
    save(out/'results.json',records)
    lines=['# Frozen prior / DPS attribution','',
        'Same validation patch, seed and frozen step1750 online checkpoint. Synthetic background comes from LLC truth; not real MUR accuracy evidence.',
        '', '| case | configuration | steps | background weight | cap degC | cloud RMSE | ocean RMSE | bias | highpass corr |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in records:
        m=row['metrics']
        lines.append(f'| {row["case"]} | {row["name"]} | {row["steps"]} | {row["weight"]} | {row["cap"]} | {m["cloud_rmse"]:.4f} | {m["ocean_rmse"]:.4f} | {m["ocean_bias"]:.4f} | {m["hp_correlation"]:.4f} |')
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--ckpt',required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False)
    before=snapshot();save(out/'training_before.json',before)
    for i in range(4):
        free,total=torch.cuda.mem_get_info(i)
        if free<total*.41+512*1024**2:
            raise RuntimeError('Insufficient shared GPU memory; no other job changed')
        torch.cuda.set_per_process_memory_fraction(.41,i)
    torch.cuda.set_device(0)
    d=ROOT/'outputs/reports/20261210_uncond24'
    manifest_path=d/'data_24x1h/manifest.json'
    manifest=json.loads(manifest_path.read_text())
    domain=np.load(manifest_path.parent/'domain.npz')['ocean']
    ck=torch.load(a.ckpt,map_location='cpu',weights_only=False)
    assert ck['data_manifest']==manifest
    config=ck['config'];step=ck['step']
    net=build_uncond_model(config,manifest['norm']['sigma_data']).eval().requires_grad_(False)
    net.load_state_dict(ck['model'],strict=True)
    del ck;gc.collect()
    net=net.to('cuda:0')
    enable_posterior_checkpoint(net,4,bf16_features=True,decoder_devices=['cuda:1','cuda:2','cuda:3'])
    truthfile=ROOT/'outputs/reports/20261210_154238_uncond24_fullfield_posterior_smoke/llc_truth.npy'
    truth=np.load(truthfile,mmap_mode='r')
    save(out/'config.json',dict(checkpoint=str(Path(a.ckpt).resolve()),step=step,seed=10419,
        sigma_data=manifest['norm']['sigma_data'],normalization=manifest['norm'],
        scope='fixed validation diagnostics; no training; synthetic background; no full-field quality claim'))
    cases={}
    prior=[]
    for name in ['coastal','ocean']:
        c=load_window(d/(name+'_posterior_preflight_input.npz'),manifest,domain)
        y,x=map(int,c['patch_yx']);gt=np.array(truth[:,y:y+256,x:x+256])
        E=torch.from_numpy(np.broadcast_to(c['E'],(1,24,1,256,256)).copy()).to('cuda:0').float()
        clean=torch.from_numpy(np.where(c['E'],(gt-c['mu'])/c['scale'],0)[None,:,None].astype('f4')).to('cuda:0')
        cases[name]=(c,gt,E)
        g=torch.Generator(device='cuda:0').manual_seed(817)
        noise=torch.randn(clean.shape,device='cuda:0',generator=g)
        for sigma in [.1,.3,1.,3.,10.]:
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                denoised=net(clean+sigma*noise*E,torch.tensor(sigma,device='cuda:0'),E)
            pred=denoised[0,-1,0].float().cpu().numpy()*c['scale']+c['mu']
            prior.append(dict(case=name,sigma=sigma,noisy_rmse_degc=float(sigma*c['scale']),
                metrics=measure(pred,gt[-1],c)))
            save(out/'prior_denoising.json',prior)
        # Differentiate each term separately through the full 24-frame network.
        terms=build_terms(c,'cuda:0')
        gradient_rows=[]
        for sigma in [.3,3.]:
            state=(clean+sigma*noise*E).detach().requires_grad_(True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                estimate=net(state,torch.tensor(sigma,device='cuda:0'),E)
                gradients=[]
                for i,term in enumerate(terms):
                    loss=term.loss(estimate,E).sum()
                    grad=torch.autograd.grad(loss,state,retain_graph=i<len(terms)-1)[0]
                    gradients.append(grad.detach())
                norms=[float(g.square().sum().sqrt()) for g in gradients]
                ratio=norms[1]/max(norms[0],1e-20)
                cosine=float((gradients[0]*gradients[1]).sum()/(gradients[0].norm()*gradients[1].norm()).clamp_min(1e-20))
                gradient_rows.append(dict(sigma=sigma,observation_gradient_l2=norms[0],
                    background_gradient_l2=norms[1],background_to_observation_ratio=ratio,cosine=cosine))
            del estimate,gradients,state,grad,loss
        save(out/(name+'_gradient_balance.json'),gradient_rows)
        E_cpu=c['E'].astype(bool)
        base=measure(c['mur'],gt[-1],c)
        save(out/(name+'_background_baseline.json'),base)
    records=[]
    plans=[dict(name='prior8',steps=8,weight=0,cap=.25,guidance=0),
           dict(name='default8',steps=8,weight=1,cap=.25,guidance=1),
           dict(name='background64_8',steps=8,weight=64,cap=.25,guidance=1),
           dict(name='background_only8',steps=8,weight=64,cap=.25,guidance=1,background_only=True),
           dict(name='default32',steps=32,weight=1,cap=.25,guidance=1),
           dict(name='background64_cap1_8',steps=8,weight=64,cap=1.,guidance=1)]
    def run(name,plan):
        c,gt,E=cases[name]
        terms=build_terms(c,'cuda:0',mur_weight=plan['weight'])
        if plan.get('background_only'):terms=[t for t in terms if t.name=='mur_background']
        start=time.time()
        save(out/'state.json',dict(phase='sampling',case=name,plan=plan,started=start))
        def progress(row):
            save(out/'state.json',dict(phase='sampling',case=name,plan=plan,completed_step=row['step']+1,started=start))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            result=posterior_heun_sample(net,E,terms,steps=plan['steps'],seed=10419,
                guidance_scale=plan['guidance'],max_guidance_rms=plan['cap']/c['scale'],progress=progress)
        pred=result.current[0,0].float().cpu().numpy()*c['scale']+c['mu']
        np.savez_compressed(out/(name+'_'+plan['name']+'.npz'),current=pred,E=c['E'],truth=gt[-1])
        row=dict(case=name,**plan,seconds=time.time()-start,metrics=measure(pred,gt[-1],c),
            clipped_steps=sum(t['unclipped_guidance_rms']>t['guidance_rms']*1.001 for t in result.trace))
        save(out/(name+'_'+plan['name']+'_trace.json'),result.trace)
        records.append(row);report(out,records)
        print(json.dumps(row),flush=True)
    for plan in plans:run('coastal',plan)
    # Check whether the winning coastal change transfers to a second patch.
    baseline=next(row for row in records if row['name']=='default8')
    best=min(records,key=lambda row:row['metrics']['cloud_rmse'])
    run('ocean',plans[1])
    chosen=next(p for p in plans if p['name']==best['name'])
    if chosen['name']!='default8':run('ocean',chosen)
    after=snapshot();save(out/'training_after.json',after)
    assert all(v.grad is None for v in net.parameters())
    assert before['hashes']==after['hashes']
    save(out/'state.json',dict(phase='complete',checkpoint_step=step,
        training_code_unchanged=True,weight_gradients_absent=True,finished=time.time()))


if __name__=='__main__':
    main()
