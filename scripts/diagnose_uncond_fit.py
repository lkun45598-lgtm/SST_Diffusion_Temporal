"""Compare fixed-noise train/val errors on fresh cases at a stage boundary."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from training.uncond_dataset import LLCUnconditionalDataset


@torch.no_grad()
def diagnose(net,current_checkpoint,manifest,request,out):
    from score_uncond import choose_cases
    spec=json.loads(Path(request).read_text())
    current=torch.load(current_checkpoint,map_location='cpu',weights_only=False)
    best=torch.load(spec['reference_checkpoint'],map_location='cpu',weights_only=False)
    if best['config']!=current['config'] or best['data_manifest']!=current['data_manifest']:
        raise ValueError('Diagnostic checkpoints disagree in model or data configuration')
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    sigmas=(.01,.1,.3,1.,3.,10.)
    datasets={}
    ids={}
    for split,count in [('train',16),('val',32)]:
        dataset=LLCUnconditionalDataset(manifest,split=split,length=10000,seed=10419)
        datasets[split]=dataset
        ids[split]=choose_cases(dataset,count)
    models=[('reference_online',best,'model'),('current_online',current,'model'),('current_ema',current,'ema')]
    result=dict(reference_step=best['step'],current_step=current['step'],sigmas=list(sigmas),
                sample_ids=ids,seed=10419,models={},paired_differences={})
    for label,checkpoint,weights in models:
        net.load_state_dict(checkpoint[weights],strict=True)
        net.eval()
        values={}
        for split,dataset in datasets.items():
            rows=[]
            metadata=[]
            for case,index in enumerate(ids[split]):
                if time.time()>spec['deadline']-300:
                    raise TimeoutError('Insufficient remaining budget for fit diagnostic')
                sample=dataset[index]
                x=sample['x'][None].cuda()
                E=sample['E'][None].cuda()
                losses=[]
                for j,sigma in enumerate(sigmas):
                    generator=torch.Generator().manual_seed(950000+case*100+j)
                    noise=torch.randn(x.shape,generator=generator).cuda()
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        prediction=net(x+sigma*noise*E,torch.tensor([sigma],device='cuda'),E)
                    weight=(sigma*sigma+net.sigma_data**2)/(sigma*net.sigma_data)**2
                    losses.append(float((weight*(prediction-x).square()*E).sum()/E.sum()))
                if not np.isfinite(losses).all():
                    raise FloatingPointError('Nonfinite fit diagnostic loss')
                rows.append(losses)
                metadata.append(dict(index=index,start=sample['time_start'],end=sample['time_end'],patch=sample['patch_yx'].tolist()))
                print(f'Fit diagnostic {label} {split} {case+1}/{len(ids[split])}',flush=True)
            array=np.asarray(rows)
            values[split]=dict(mean=float(array.mean()),by_sigma=array.mean(0).tolist(),
                               per_case=array.tolist(),case_metadata=metadata)
        result['models'][label]=dict(step=checkpoint['step'],weights=weights,**values)
        (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    for label in ('current_online','current_ema'):
        paired={}
        for split in datasets:
            reference=np.asarray(result['models']['reference_online'][split]['per_case'])
            other=np.asarray(result['models'][label][split]['per_case'])
            delta=(other-reference).mean(1)
            paired[split]=dict(mean_delta=float(delta.mean()),median_delta=float(np.median(delta)),
                               fraction_cases_worse=float(np.mean(delta>0)),
                               delta_by_sigma=(other-reference).mean(0).tolist())
        result['paired_differences'][label]=paired
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    lines=['# 固定噪声训练与验证诊断','',
           '新抽取 16 个 train、32 个 val 序列，使用同一空间采样规则、噪声等级和噪声种子。',
           '序列可能存在时空相关，下面数值作为配对诊断，不作独立样本显著性检验。','',
           '| 权重 | 步数 | 固定 train loss | 固定 val loss |','|---|---:|---:|---:|']
    for label,record in result['models'].items():
        lines.append(f'| {label} | {record["step"]} | {record["train"]["mean"]:.6f} | {record["val"]["mean"]:.6f} |')
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    return result
