"""Common-noise validation and distributional checks for unconditional priors."""
import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.frame_checkpoint import enable_frame_checkpoint
from training.uncond_dataset import LLCUnconditionalDataset
from training.uncond_edm import build_uncond_model,uncond_heun_sample
from evaluate_uncond_prior import statistics


def save_preview(real,generated,mask,patch_yx,checkpoint,weights,step,case,sampling_steps=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from training import grids,plotstyle
    y,x=map(int,patch_yx)
    p=real.shape[-1]
    extent=(float(grids.LON[x])-.01,float(grids.LON[x+p-1])+.01,
            float(grids.LAT[y+p-1])-.01,float(grids.LAT[y])+.01)
    active=mask[0,0].astype(bool)
    limits=np.concatenate([real[:,0][:,active].ravel(),generated[:,0][:,active].ravel()])
    vmin,vmax=map(float,np.quantile(limits,[.01,.99]))
    cmap=plt.get_cmap('RdYlBu_r').copy()
    cmap.set_bad((0,0,0,0))
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for row,(label,array) in enumerate((('LLC reference',real),('Unconditional sample',generated))):
        for column,frame in enumerate((0,12,23)):
            ax=axes[row,column]
            plotstyle.gray_base(ax,~active,extent)
            im=plotstyle.draw(ax,array[frame,0],~active,cmap,vmin,vmax,extent)
            ax.set_title(f'{label}\n{frame} h',fontweight='bold')
            ax.set_xlabel('Longitude (degrees E)')
            ax.set_ylabel('Latitude (degrees N)')
    fig.colorbar(im,ax=axes.ravel().tolist(),label='SST (degC)',extend='both',shrink=.85)
    fig.suptitle(f'{checkpoint.parent.name} | step {step} | {weights} | Heun {sampling_steps}',fontweight='bold')
    date=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d')
    run=f'{checkpoint.parent.parent.name}_{checkpoint.parent.name}'
    path=plotstyle.fig_path(run,'patches',f'uncond_{weights}_case{case}_step{step}_s{sampling_steps}_{date}_k1')
    plotstyle.save_fig(fig,path)
    plt.close(fig)
    return str(path)


def rank_candidates(records):
    """Equal mean rank across four metric families; common-noise loss breaks ties."""
    keys=('denoising_loss','distribution_error','spatial_error','temporal_error')
    eligible=[dict(record) for record in records if all(math.isfinite(record['metrics'][key]) for key in keys)]
    for record in eligible:
        record['rank_score']=float(np.mean([1+sum(other['metrics'][key]<record['metrics'][key] for other in eligible) for key in keys]))
    return sorted(eligible,key=lambda record:(record['rank_score'],record['metrics']['denoising_loss'],record['name']))


def log_ratio(a,b):
    return float(np.mean(np.abs(np.log((np.asarray(a)+1e-8)/(np.asarray(b)+1e-8)))))


def choose_cases(dataset,count):
    sea=[]
    coast=[]
    for i in range(len(dataset)):
        sample=dataset[i]
        fraction=float(sample['E'][0].mean())
        if fraction==1 and len(sea)<(count+1)//2:
            sea.append(i)
        elif .3<=fraction<.9 and len(coast)<count//2:
            coast.append(i)
        if len(sea)+len(coast)==count:
            return sea+coast
    raise RuntimeError('Could not assemble fixed offshore/coastal validation cases')


@torch.no_grad()
def evaluate(checkpoint,manifest,out,weights='model',samples=8,steps=16,validation_only=False):
    torch.set_num_threads(2)
    checkpoint=Path(checkpoint)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    cfg=ck['config']
    dataset=LLCUnconditionalDataset(manifest,split='val',length=10000,seed=419)
    if ck['data_manifest']!=dataset.manifest:
        raise ValueError('Checkpoint and validation data manifests disagree')
    net=build_uncond_model(cfg,dataset.manifest['norm']['sigma_data']).cuda().eval()
    net.load_state_dict(ck[weights],strict=True)
    enable_frame_checkpoint(net,4)
    ids=choose_cases(dataset,samples)
    sigmas=(.01,.1,.3,1.,3.,10.)
    numerators=np.zeros(len(sigmas))
    denominators=np.zeros(len(sigmas))
    real_pool=[]
    generated_pool=[]
    real_stats=[]
    generated_stats=[]
    per_case=[]
    for case,index in enumerate(ids):
        batch=dataset[index]
        x=batch['x'][None].cuda()
        E=batch['E'][None].cuda()
        for j,sigma in enumerate(sigmas):
            generator=torch.Generator().manual_seed(150000+case*100+j)
            noise=torch.randn(x.shape,generator=generator).cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                denoised=net(x+sigma*noise*E,torch.tensor([sigma],device='cuda'),E)
            weight=(sigma*sigma+net.sigma_data**2)/(sigma*net.sigma_data)**2
            numerators[j]+=float((weight*(denoised-x).square()*E).sum())
            denominators[j]+=float(E.sum())
        if not validation_only:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                generated=uncond_heun_sample(net,E,steps=steps,seed=20261210+case)[0].cpu().numpy()
            mask=batch['E'].numpy()
            real=np.where(mask,batch['x'].numpy()*dataset.scale+dataset.mu,0)
            generated=np.where(mask,generated*dataset.scale+dataset.mu,0)
            if not np.isfinite(generated).all():
                raise FloatingPointError('Nonfinite generated sequence')
            np.savez_compressed(out/f'case_{case:02d}.npz',real=real,generated=generated,E=mask,
                                time_start=batch['time_start'],time_end=batch['time_end'],patch_yx=batch['patch_yx'].numpy())
            reference=statistics(real,mask,dataset.stride)
            prediction=statistics(generated,mask,dataset.stride)
            real_stats.append(reference)
            generated_stats.append(prediction)
            active=mask.astype(bool)
            real_pool.append(real[active][::17])
            generated_pool.append(generated[active][::17])
            record=dict(case=case,dataset_index=index,real=reference,generated=prediction)
            if case in (0,(samples+1)//2):
                try:
                    record['preview']=save_preview(real,generated,mask,batch['patch_yx'],checkpoint,weights,ck['step'],case,steps)
                except (ImportError,RuntimeError,ValueError,OSError) as failure:
                    record['preview_error']=str(failure)
            per_case.append(record)
        print(f'evaluation case {case+1}/{samples}',flush=True)
    losses=numerators/denominators
    result=dict(checkpoint=str(checkpoint.resolve()),checkpoint_step=ck['step'],weights=weights,
                sample_ids=ids,sigmas=list(sigmas),loss_by_sigma=losses.tolist(),
                denoising_loss=float(losses.mean()),sampling_steps=steps,per_case=per_case)
    if not validation_only:
        reference=np.concatenate(real_pool)
        prediction=np.concatenate(generated_pool)
        quantiles=[.01,.05,.5,.95,.99]
        distribution=float(np.abs(np.quantile(reference,quantiles)-np.quantile(prediction,quantiles)).mean()/max(float(reference.std()),.1))
        result['outside_physical_range_fraction']=float(np.mean((prediction < -3)|(prediction > 45)))
        result['distribution_error']=distribution+result['outside_physical_range_fraction']
        grad_real=np.sqrt(np.mean([row['gradient_rms_degC_per_pixel']**2 for row in real_stats]))
        grad_pred=np.sqrt(np.mean([row['gradient_rms_degC_per_pixel']**2 for row in generated_stats]))
        psd_real=np.mean([row['psd_energy_cycles_per_pixel'] for row in real_stats if 'psd_energy_cycles_per_pixel' in row],axis=0)
        psd_pred=np.mean([row['psd_energy_cycles_per_pixel'] for row in generated_stats if 'psd_energy_cycles_per_pixel' in row],axis=0)
        result['spatial_error']=float(np.mean([log_ratio(grad_pred,grad_real),log_ratio(psd_pred,psd_real)]))
        temporal=[]
        for lag in (1,6,12):
            key=f'delta_{lag}h_rms'
            rms_real=np.sqrt(np.mean([row[key]**2 for row in real_stats]))
            rms_pred=np.sqrt(np.mean([row[key]**2 for row in generated_stats]))
            temporal.append(log_ratio(rms_pred,rms_real))
        result['temporal_error']=float(np.mean(temporal))
        result['generation_score_definition']='Equal mean candidate rank across fixed-sigma loss, SST distribution, spatial gradient/PSD, temporal increments; lower is better.'
    numeric=[result['denoising_loss']]+[result[key] for key in ('distribution_error','spatial_error','temporal_error') if key in result]
    if not all(math.isfinite(value) for value in numeric):
        raise FloatingPointError('Nonfinite evaluation metric')
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({key:result[key] for key in ('checkpoint_step','weights','denoising_loss','distribution_error','spatial_error','temporal_error') if key in result}),flush=True)
    request=out.parent/'fit_diagnostic_request.json'
    if validation_only and request.exists():
        spec=json.loads(request.read_text())
        if ck['step']>=spec['minimum_step']:
            from diagnose_uncond_fit import diagnose
            diagnostic_out=out.parent/f'fit_diagnostic_step{ck["step"]}'
            try:
                diagnose(net,checkpoint,manifest,request,diagnostic_out)
                request.rename(out.parent/'fit_diagnostic_completed.json')
            except Exception as failure:
                (out.parent/'fit_diagnostic_failure.json').write_text(json.dumps(dict(error=str(failure)),indent=2))
                request.rename(out.parent/'fit_diagnostic_failed_request.json')
                raise
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--ckpt',required=True)
    p.add_argument('--manifest',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--weights',choices=['model','ema'],default='model')
    p.add_argument('--samples',type=int,default=8)
    p.add_argument('--steps',type=int,default=16)
    p.add_argument('--validation-only',action='store_true')
    args=p.parse_args()
    if args.samples<2:
        p.error('At least two cases are required for offshore/coastal coverage')
    evaluate(args.ckpt,args.manifest,args.out,args.weights,args.samples,args.steps,args.validation_only)


if __name__=='__main__':
    main()
