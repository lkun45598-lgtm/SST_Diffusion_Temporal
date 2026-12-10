"""Full-field current-hour reconstruction from the past/current 24 observations."""
import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training import grids
from training.uncond_edm import build_uncond_model
from training.uncond_posterior import (GaussianObservation,TiledDenoiser,
    enable_posterior_checkpoint,posterior_heun_sample,validate_window)


def load_window(path,manifest,prior_domain,*,allow_unverified_mur=False):
    """NPZ uses degC, UTC times, north-first latitude and west-first longitude."""
    with np.load(path,allow_pickle=False) as z:
        required={'times','target_time','units','observed','valid','E','lat','lon'}
        if required-set(z.files):
            raise ValueError(f'Missing input fields {sorted(required-set(z.files))}')
        case={key:z[key].copy() for key in z.files}
    if str(case['units'].item())!='degC':
        raise ValueError('Input units must explicitly be degC; convert Kelvin before packing')
    mask=case['E']
    if mask.ndim!=2 or not np.isin(mask,[0,1]).all() or not mask.any():
        raise ValueError('E must be a nonempty 2D binary fixed domain')
    h,w=mask.shape
    full_shape=prior_domain.shape
    if (h,w)==full_shape:
        y,x=0,0
    else:
        if 'patch_yx' not in case or case['patch_yx'].shape!=(2,) or not np.issubdtype(case['patch_yx'].dtype,np.integer):
            raise ValueError('A subset requires integer patch_yx on the trained grid')
        y,x=map(int,case['patch_yx'])
    if y<0 or x<0 or y+h>full_shape[0] or x+w>full_shape[1]:
        raise ValueError('Input extends outside the prior domain')
    if not np.array_equal(mask.astype(bool),prior_domain[y:y+h,x:x+w].astype(bool)):
        raise ValueError('Input E differs from the LLC prior domain')
    if (case['lat'].shape!=(h,) or case['lon'].shape!=(w,)
            or not np.allclose(case['lat'],grids.LAT[y:y+h],atol=1e-5,rtol=0)
            or not np.allclose(case['lon'],grids.LON[x:x+w],atol=1e-5,rtol=0)):
        raise ValueError('Input coordinates differ from the trained north-first grid')
    if case['observed'].shape!=(24,h,w) or case['valid'].shape!=(24,h,w):
        raise ValueError('observed and valid must have shape [24,H,W]')
    if not np.isin(case['valid'],[0,1]).all():
        raise ValueError('valid must be binary')
    case['valid']=case['valid'].astype(bool)&mask.astype(bool)[None]
    if not np.isfinite(case['observed'][case['valid']]).all():
        raise ValueError('Valid observations must be finite')
    mu,scale=manifest['norm']['mu'],manifest['norm']['scale']
    if not math.isfinite(mu) or not math.isfinite(scale) or scale<=0:
        raise ValueError('Checkpoint normalization must be finite with positive scale')
    case['normalized_observed']=np.where(case['valid'],(case['observed']-mu)/scale,0).astype('f4')
    metadata={}
    if 'mur' in case:
        if 'mur_time' not in case or 'mur_valid' not in case:
            raise ValueError('MUR requires mur_time and mur_valid')
        if case['mur'].shape!=(h,w) or case['mur_valid'].shape!=(h,w) or not np.isin(case['mur_valid'],[0,1]).all():
            raise ValueError('MUR and mask must match the full-field spatial shape')
        case['mur_valid']=case['mur_valid'].astype(bool)&mask.astype(bool)
        if not np.isfinite(case['mur'][case['mur_valid']]).all():
            raise ValueError('Valid MUR background values must be finite')
        case['normalized_mur']=np.where(case['mur_valid'],(case['mur']-mu)/scale,0).astype('f4')
        metadata={key:str(case[key].item()) for key in ('mur_time','mur_available_time','mur_support_end') if key in case}
    case['time_info']=validate_window(case['times'],str(case['target_time'].item()),
                       allow_unverified_mur=allow_unverified_mur,**metadata)
    case.update(mu=mu,scale=scale,patch_yx=np.array([y,x]),is_full_field=(h,w)==full_shape)
    return case


def build_terms(case,device,obs_error_degc=.5,mur_error_degc=1.,mur_weight=1.,mur_block=8):
    values=torch.from_numpy(case['normalized_observed'][None,:,None]).to(device)
    mask=torch.from_numpy(case['valid'][None,:,None]).to(device)
    terms=[GaussianObservation(values,mask,obs_error_degc/case['scale'],name='hourly_observations')]
    if 'mur' in case and mur_weight>0:
        values=torch.from_numpy(case['normalized_mur'][None,None,None]).to(device)
        mask=torch.from_numpy(case['mur_valid'][None,None,None]).to(device)
        terms.append(GaussianObservation(values,mask,mur_error_degc/case['scale'],
                     frame_indices=(-1,),block=mur_block,weight=mur_weight,name='mur_background'))
    return terms


def field_diagnostics(current,E):
    values=np.asarray(current)[np.asarray(E,dtype=bool)]
    finite=bool(np.isfinite(values).all())
    bad=int(((values < -3)|(values > 45)|~np.isfinite(values)).sum())
    return dict(finite_ocean=finite,physical_range_pass=finite and bad==0,
        out_of_range_ocean_pixels=bad,
        ocean_range_degc=[float(np.nanmin(values)),float(np.nanmax(values))])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt',required=True)
    p.add_argument('--manifest',required=True)
    p.add_argument('--input',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--weights',choices=['model','ema'],default='model')
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--stride',type=int,default=128)
    p.add_argument('--seed',type=int,default=419)
    p.add_argument('--obs-error-degc',type=float,default=.5)
    p.add_argument('--mur-error-degc',type=float,default=1.)
    p.add_argument('--mur-weight',type=float,default=1.)
    p.add_argument('--mur-block',type=int,default=8)
    p.add_argument('--guidance-scale',type=float,default=1.)
    p.add_argument('--max-guidance-rms-degc',type=float,default=.25)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--decoder-device',help='Optional second visible GPU, e.g. cuda:1')
    p.add_argument('--decoder-devices',help='Optional comma-separated decoder stage GPUs, e.g. cuda:1,cuda:2,cuda:3')
    p.add_argument('--memory-fraction',type=float,default=.8)
    p.add_argument('--frame-chunk',type=int,default=4)
    p.add_argument('--bf16-features',action='store_true',help='Use BF16 spatial features for shared GPU memory limits')
    p.add_argument('--allow-unverified-mur',action='store_true',
                   help='Retrospective wiring test only; no claim of realtime MUR causality')
    p.add_argument('--allow-subset',action='store_true',help='Explicit patch diagnostic; default requires full field')
    p.add_argument('--save-sequence',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(2)
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=False)
    try:
        manifest_path=Path(a.manifest)
        manifest=json.loads(manifest_path.read_text())
        domain=np.load(manifest_path.parent/'domain.npz')['ocean'].astype(bool)
        case=load_window(a.input,manifest,domain,allow_unverified_mur=a.allow_unverified_mur)
        if not case['is_full_field'] and not a.allow_subset:
            raise ValueError('Default output must cover the full prior domain; subset needs --allow-subset')
        devices=[0]
        if a.decoder_device and a.decoder_devices:
            raise ValueError('Choose decoder-device or decoder-devices')
        placements=a.decoder_devices.split(',') if a.decoder_devices else ([a.decoder_device] if a.decoder_device else [])
        for placement in placements:
            decoder=torch.device(placement)
            if a.device!='cuda' or decoder.type!='cuda' or decoder.index is None:
                raise ValueError('Decoder devices must name visible CUDA devices')
            devices=sorted(set(devices+[decoder.index]))
        if a.device=='cuda':
            if not 0<a.memory_fraction<=1:
                raise ValueError('memory-fraction must be in (0,1]')
            for device_index in devices:
                free,total=torch.cuda.mem_get_info(device_index)
                if free<a.memory_fraction*total+512*1024**2:
                    raise RuntimeError('Insufficient free GPU memory for the configured limit plus headroom')
                torch.cuda.set_per_process_memory_fraction(a.memory_fraction,device_index)
            torch.cuda.set_device(0)
        primary=torch.device('cuda:0' if a.device=='cuda' else 'cpu')
        ck=torch.load(a.ckpt,map_location='cpu',weights_only=False)
        cfg=ck['config']
        if ck['data_manifest']!=manifest or cfg['frames']!=24 or cfg.get('stride_hours',1)!=1:
            raise ValueError('Checkpoint must match the hourly 24-frame data/normalization manifest')
        net=build_uncond_model(cfg,manifest['norm']['sigma_data']).eval()
        loaded=net.load_state_dict(ck[a.weights],strict=True)
        checkpoint_step=ck['step']
        del ck
        gc.collect()
        net.requires_grad_(False)
        net=net.to(primary)
        enable_posterior_checkpoint(net,a.frame_chunk,bf16_features=a.bf16_features,
            decoder_devices=placements or None)
        model=TiledDenoiser(net,patch=cfg['patch'],stride=a.stride)
        E=torch.from_numpy(np.broadcast_to(case['E'],(1,24,1,*case['E'].shape)).copy()).to(primary).float()
        terms=build_terms(case,primary,a.obs_error_degc,a.mur_error_degc,a.mur_weight,a.mur_block)
        config=dict(vars(a),checkpoint_step=checkpoint_step,normalization=manifest['norm'],
                     time=case['time_info'],shape=list(E.shape),primary_device=str(primary),is_full_field=case['is_full_field'],
                     strict_load=str(loaded),method='EDM Heun with denoised-likelihood guidance; approximate posterior',
                     prior='overlap-blended patch prior with shared full-field state')
        (out/'config.json').write_text(json.dumps(config,indent=2))
        print(json.dumps(dict(status='sampling',shape=list(E.shape),checkpoint_step=checkpoint_step)),flush=True)
        if a.device=='cuda':
            for device_index in devices:
                torch.cuda.reset_peak_memory_stats(device_index)
                torch.cuda.synchronize(device_index)
        start=time.perf_counter()
        def progress(row):
            with (out/'progress.jsonl').open('a') as f:
                f.write(json.dumps(row,allow_nan=False)+'\n')
            print(json.dumps(row,allow_nan=False),flush=True)
        with torch.autocast(a.device,dtype=torch.bfloat16,enabled=a.device=='cuda'):
            result=posterior_heun_sample(model,E,terms,steps=a.steps,seed=a.seed,
                guidance_scale=a.guidance_scale,max_guidance_rms=a.max_guidance_rms_degc/case['scale'],
                return_sequence=a.save_sequence,progress=progress)
        if a.device=='cuda':
            for device_index in devices:
                torch.cuda.synchronize(device_index)
        elapsed=time.perf_counter()-start
        current=result.current[0,0].float().cpu().numpy()*case['scale']+case['mu']
        current=np.where(case['E'],current,np.nan).astype('f4')
        saved=dict(current=current,observed=np.where(case['valid'],case['observed'],np.nan),
                   valid=case['valid'],E=case['E'],lat=case['lat'],lon=case['lon'],
                   times=case['times'],target_time=case['target_time'],units='degC')
        if 'mur' in case:
            saved.update(mur=np.where(case['mur_valid'],case['mur'],np.nan),mur_valid=case['mur_valid'])
        if a.save_sequence:
            saved['sequence']=np.where(case['E'][None],
                    result.sequence[0,:,0].float().cpu().numpy()*case['scale']+case['mu'],np.nan)
        np.savez_compressed(out/'current_field.npz',**saved)
        current_valid=case['valid'][-1]
        sanity=field_diagnostics(current,case['E'])
        metrics=dict(status='complete' if sanity['physical_range_pass'] else 'physical_range_failure',
            elapsed_seconds=elapsed,output_shape=list(current.shape),**sanity,
            observed_pixels_per_hour=case['valid'].sum((1,2)).tolist(),
            current_observation_rmse_degc=float(np.sqrt(np.square(
                current[current_valid]-case['observed'][-1][current_valid]).mean())) if current_valid.any() else None,
            peak_allocated_gib=max(torch.cuda.max_memory_allocated(i) for i in devices)/1024**3 if a.device=='cuda' else None,
            peak_reserved_gib=max(torch.cuda.max_memory_reserved(i) for i in devices)/1024**3 if a.device=='cuda' else None,
            peak_allocated_per_device_gib=[torch.cuda.max_memory_allocated(i)/1024**3 for i in devices] if a.device=='cuda' else None,
            tiling=model.last_diagnostics,time=case['time_info'],trace=result.trace)
        (out/'metrics.json').write_text(json.dumps(metrics,indent=2,allow_nan=False))
        print(json.dumps({key:value for key,value in metrics.items() if key!='trace'},allow_nan=False),flush=True)
        if not sanity['physical_range_pass']:
            raise RuntimeError('Generated current SST failed the [-3,45] degC sanity range; '
                               'raw output retained, not clipped. Increase sampling steps and inspect the prior.')
    except Exception as failure:
        (out/'failure.json').write_text(json.dumps(dict(type=type(failure).__name__,message=str(failure)),indent=2))
        raise


if __name__=='__main__':
    main()
