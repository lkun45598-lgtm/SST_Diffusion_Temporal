"""Frozen, date-disjoint JAXA validation panel and checkpoint evaluation.

Run from the original project root. All arrays and checkpoints stay on server.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, str(Path.cwd()))
OUT = Path(__file__).resolve().parent
MANIFEST = OUT / 'validation_manifest.json'
BASE = Path('outputs/experiments/20261213_1907_llc_llc_full_b1_resjoint_pmm0.6_ext90k/ckpt_step090000.pt')
OLD = Path('outputs/reports/20261215_0448_jaxa_coarse_pair/manifest.json')
SEED = 20261222
K, STEPS = 4, 24
PER_GROUP = 16


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def save(path, obj):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with tmp.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def dataset():
    from training.dataset import SSTDataset, split_labels
    from training.cloudmask import get_bank
    bank = get_bank()
    lab = split_labels(bank.t)
    pool = bank.cons_pool(12)
    bank._cons[12] = pool[(lab[pool] == 0) & (lab[pool+11] == 0)]
    ds = SSTDataset('jaxa', frames=12, split='val', seed=SEED, ratio=(0,1), min_vis=False,
                    global_in=True, target='last', fusion=True)
    assert np.array_equal(ds.t, bank.t)
    original = ds._full_masks

    def capture(s,j):
        capture.ids = int(s), int(j)
        return original(s,j)

    ds._full_masks = capture
    return ds, capture, lab


def fetch(ds, capture, lab, i):
    b = ds[i]
    s, donor = capture.ids
    assert (lab[s:s+12] == 1).all() and (lab[donor:donor+12] == 0).all()
    assert np.all(np.diff(ds.t[s:s+12]) == np.timedelta64(1,'h'))
    assert np.all(np.diff(ds.t[donor:donor+12]) == np.timedelta64(1,'h'))
    y,x = map(int,b['yx']); sl = (slice(y,y+256),slice(x,x+256))
    visible = b['V'][:,0].numpy()>0
    held = b['L'][-1,0].numpy()>0
    sea = b['E'][-1,0].numpy()>0
    qual = ds.ql[s+11][sl]
    q5 = held & (qual==5)
    original_q5 = (held | visible[-1]) & (qual==5)
    assert not (held & visible[-1]).any()
    assert (held <= sea).all()
    cond = b['C'][0].numpy()
    assert np.array_equal(cond[:12],np.where(visible,b['x'][:,0].numpy(),0))
    h = hashlib.sha256()
    for a in (cond,b['Gx'].numpy(),b['pos'].numpy()):
        h.update(np.ascontiguousarray(a).tobytes())
    truth = b['x'][-1,0].numpy()*ds.scale+ds.mu
    truth = np.where(held|visible[-1],truth,np.nan).astype('f4')
    missing12 = ~visible.any(0)
    n5 = int(q5.sum())
    record = dict(sample=int(i),start=s,donor=donor,UTC=str(ds.t[s+11]),yx=[y,x],
                  n_Q5=n5,n_Q4plus=int(held.sum()),empty12_fraction=float((q5&missing12).sum()/max(n5,1)),
                  input_sha256=h.hexdigest(),score_sha256=digest(q5),truth_sha256=digest(truth))
    return record, b, truth, visible, held, q5, original_q5, sea


def prepare():
    assert not MANIFEST.exists()
    ds,capture,lab = dataset()
    old_days = {str(ds.t[int(row['s'])+11])[:10] for row in read(OLD)['val']}
    dates = set(old_days)
    groups = [[] for _ in range(4)]
    for i in range(3000):
        if all(len(g)==PER_GROUP for g in groups): break
        row,*_ = fetch(ds,capture,lab,i)
        if row['n_Q5']<2048 or row['UTC'][:10] in dates: continue
        group = min(3,int(row['empty12_fraction']*4))
        if len(groups[group])>=PER_GROUP: continue
        row['group']=group
        dates.add(row['UTC'][:10]); groups[group].append(row)
        if sum(map(len,groups))%8==0:
            print('PRELOCK',i,[len(g) for g in groups],flush=True)
    assert all(len(g)==PER_GROUP for g in groups), [len(g) for g in groups]
    rows = [row for group in groups for row in group]
    assert len({r['UTC'][:10] for r in rows})==len(rows)
    save(MANIFEST,dict(scope='fixed geometry-stratified JAXA VAL patches; excludes old 32 target dates; no TEST.',
                       seed=SEED,K=K,steps=STEPS,valid_window_count=len(ds.starts),
                       split='val',donor='train only, contiguous 12h',primary='original Q5, artificially withheld',
                       group_edges=[0,.25,.50,.75,1.0],rows=rows))
    print('MANIFEST_READY',len(rows),sha(MANIFEST),flush=True)


def metric(field, truth, mask, area):
    d = field[mask].astype('f8')-truth[mask].astype('f8')
    w = area[mask]
    return dict(n=int(d.size),sse=float(d@d),sae=float(np.abs(d).sum()),bias_sum=float(d.sum()),
                area_sse=float(np.sum(w*d*d)),area_sum=float(w.sum()))


def moments(pred, ref):
    p,r=pred.astype('f8'),ref.astype('f8')
    return dict(n=int(p.size),pred_sum=float(p.sum()),ref_sum=float(r.sum()),pred_ss=float(p@p),
                ref_ss=float(r@r),cross=float(p@r),sse=float((p-r)@(p-r)))


def structure(pred, truth, q5, original_q5):
    from scipy.ndimage import gaussian_filter
    result={}
    for sigma in (2,4):
        support=gaussian_filter(original_q5.astype('f8'),sigma=sigma)
        mask=q5&(support>=.999)
        denominator=np.maximum(support,1e-12)
        ph=pred-gaussian_filter(np.where(original_q5,pred,0).astype('f8'),sigma=sigma)/denominator
        rh=truth-gaussian_filter(np.where(original_q5,truth,0).astype('f8'),sigma=sigma)/denominator
        result[f'highpass_{sigma}']=moments(ph[mask],rh[mask])
    for lag in (1,4,8):
        parts=[]
        for axis in (0,1):
            a=[slice(None)]*2; b=a.copy(); a[axis]=slice(None,-lag); b[axis]=slice(lag,None)
            a,b=tuple(a),tuple(b); mask=q5[a]&q5[b]
            parts.append(moments((pred[b]-pred[a])[mask],(truth[b]-truth[a])[mask]))
        result[f'increment_{lag}']={k:sum(p[k] for p in parts) for k in parts[0]}
    return result


def sum_dict(rows):
    return {k:sum(r[k] for r in rows) for k in rows[0]}


def summarize(rows):
    scores={}
    for method in ('diffusion','coarse'):
        scores[method]={}
        for group in rows[0]['scores'][method]:
            s=sum_dict([r['scores'][method][group] for r in rows]); n=s['n']
            scores[method][group]=dict(**s,RMSE_C=math.sqrt(s['sse']/n) if n else None,
                MSE_C2=s['sse']/n if n else None,MAE_C=s['sae']/n if n else None,
                bias_C=s['bias_sum']/n if n else None,IMSE_C2=s['area_sse']/s['area_sum'] if s['area_sum'] else None)
    struct={}
    for group in rows[0]['structure']:
        s=sum_dict([r['structure'][group] for r in rows]); n=s['n']
        vp=s['pred_ss']-s['pred_sum']**2/n if n else 0
        vr=s['ref_ss']-s['ref_sum']**2/n if n else 0
        struct[group]=dict(**s,RMSE_C=math.sqrt(s['sse']/n) if n else None,
                          corr=(s['cross']-s['pred_sum']*s['ref_sum']/n)/math.sqrt(vp*vr) if vp*vr>0 else None,
                          amplitude_ratio=math.sqrt(max(vp,0)/vr) if vr>0 else None)
    return scores,struct


def evaluate(checkpoint, step, weights):
    import torch
    from scipy.ndimage import distance_transform_edt
    from training.cond_edm import build_model,attach_coarse,residual_base,heun_sample
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.20,0)
    manifest=read(MANIFEST); assert manifest['K']==K and manifest['steps']==STEPS
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
    assert int(ck['step'])==(90000 if step==0 else step)
    cfg=ck['config']; assert cfg['frames']==12 and cfg['fusion'] and cfg['residual'] and cfg['share_features']
    if step:
        assert cfg['stage']=='jaxa' and cfg['init_from']==str(BASE) and cfg['split']=='train'
    net,_=build_model(img_resolution=256,cond_channels=26,sigma_data=.22)
    attach_coarse(net,frames=12,share_features=True)
    assert len(ck[weights])==634
    net.load_state_dict(ck[weights],strict=True); del ck
    net.detach_base=True; net.cuda().eval().requires_grad_(False)
    ds,capture,lab=dataset()
    folder=OUT/'validation'/f'step{step:06d}_{weights}'; folder.mkdir(parents=True,exist_ok=True)
    start=time.monotonic(); rows=[]
    for row in manifest['rows']:
        prefix=folder/f"case_{row['sample']:05d}"
        jpath=prefix.with_suffix('.json'); npath=prefix.with_suffix('.npz')
        if jpath.exists():
            rec=read(jpath); assert rec['input_sha256']==row['input_sha256'] and rec['fields_sha256']==sha(npath); rows.append(rec); continue
        actual,b,truth,vis,held,q5,origq5,sea=fetch(ds,capture,lab,row['sample'])
        assert all(actual[k]==row[k] for k in actual), row['sample']
        cond=b['C'].cuda(); gx=b['Gx'][None].cuda(); pos=b['pos'][None].cuda()
        seeds=[100000+97*row['sample']+k for k in range(K)]
        with torch.inference_mode():
            c=residual_base(net,gx,pos,256)
            r=heun_sample(net,cond.repeat(K,1,1,1),(K,1,256,256),steps=STEPS,seed=seeds,frames=1,
                reinject=True,obs_ch=(11,23),Gx=gx.repeat(K,1,1,1,1),pos=pos.repeat(K,1),reinject_base=c.repeat(K,1,1,1))
            ensemble=(r+c)[:,0].cpu().numpy()*ds.scale+ds.mu
            coarse=c[0,0].cpu().numpy()*ds.scale+ds.mu
        assert np.isfinite(ensemble).all() and np.allclose(ensemble[:,vis[-1]],truth[vis[-1]],atol=1e-5,rtol=0)
        pred=ensemble.mean(0).astype('f4')
        support=vis.any(0); dist=distance_transform_edt(~support) if support.any() else np.full(sea.shape,np.inf)
        mask={'Q5':q5,'Q4plus':held,'Q5_empty12':q5&~support,'Q5_D12_ge4':q5&(dist>=4),'Q5_D12_ge25':q5&(dist>=25)}
        area=np.broadcast_to(np.cos(np.deg2rad(29-.02*(row['yx'][0]+np.arange(256))))[:,None],sea.shape)
        scores={m:{g:metric(f,truth,v,area) for g,v in mask.items()} for m,f in (('diffusion',pred),('coarse',coarse))}
        struc=structure(pred,truth,q5,origq5)
        arrays=dict(pred=np.where(sea,pred,np.nan),coarse=np.where(sea,coarse,np.nan),truth=truth,
                    Q5=q5,Q4plus=held,visible12=vis,sea=sea)
        temp=npath.with_name(f'.{npath.name}.{os.getpid()}.tmp')
        with temp.open('xb') as f: np.savez_compressed(f,**arrays)
        temp.replace(npath)
        rec=dict(**row,scores=scores,structure=struc,fields_sha256=sha(npath))
        save(jpath,rec); rows.append(rec)
        print('CASE_DONE',step,weights,row['sample'],scores['diffusion']['Q5']['n'],flush=True)
    assert len(rows)==len(manifest['rows'])
    metrics,struc=summarize(rows)
    summary=dict(step=step,weights=weights,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
        manifest_sha256=sha(MANIFEST),cases=len(rows),metrics=metrics,structure=struc,
        elapsed_seconds=time.monotonic()-start,peak_GiB=torch.cuda.max_memory_allocated()/2**30)
    save(folder/'summary.json',summary)
    print('EVAL_COMPLETE',step,weights,metrics['diffusion']['Q5']['RMSE_C'],metrics['diffusion']['Q5']['IMSE_C2'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['prepare','evaluate']); p.add_argument('--ckpt',type=Path)
    p.add_argument('--step',type=int,default=0); p.add_argument('--weights',choices=['model','ema'],default='model')
    a=p.parse_args()
    if a.mode=='prepare':prepare()
    else:evaluate(a.ckpt,a.step,a.weights)
