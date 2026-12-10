"""Pack a full-field past/current 24-hour JAXA window and optional MUR background."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training import grids
from training.uncond_posterior import validate_window


def prepare_window(manifest_path,target_time,*,with_mur=False,mur_time=None,
                   mur_available_time=None,mur_support_end=None,allow_unverified_mur=False,qc_min=4):
    manifest_path=Path(manifest_path)
    manifest=json.loads(manifest_path.read_text())
    ocean=np.load(manifest_path.parent/'domain.npz')['ocean'].astype(bool)
    h,w=ocean.shape
    target=np.datetime64(target_time,'s')
    times=target-np.arange(23,-1,-1)*np.timedelta64(1,'h')
    validate_window(times,target)
    cache=Path(manifest['cache']).parent
    rows=json.loads((cache/'jaxa/index.json').read_text())
    lookup={np.datetime64(row['time'],'s'):i for i,row in enumerate(rows)}
    done=np.load(cache/'jaxa/done.npy',mmap_mode='r')
    data=np.memmap(cache/'jaxa/sst.dat',mode='r',dtype='f4',shape=(len(rows),h,w))
    quality=np.memmap(cache/'jaxa/ql.dat',mode='r',dtype='u1',shape=(len(rows),h,w))
    observed=np.full((24,h,w),np.nan,dtype='f4')
    valid=np.zeros((24,h,w),dtype=bool)
    missing=[]
    for k,stamp in enumerate(times):
        i=lookup.get(stamp)
        if i is None or not done[i]:
            missing.append(str(stamp))
            continue
        valid[k]=ocean & np.isfinite(data[i]) & (quality[i]>=qc_min)
        observed[k]=np.where(valid[k],data[i],np.nan)
    packed=dict(times=times.astype(str),target_time=str(target),units='degC',observed=observed,
                valid=valid,E=ocean,lat=grids.LAT[:h],lon=grids.LON[:w],
                missing_hours=np.array(missing,dtype='U19'),source='JAXA cached SST; quality >= '+str(qc_min))
    if with_mur:
        rows=json.loads((cache/'mur/index.json').read_text())
        done=np.load(cache/'mur/done.npy',mmap_mode='r')
        stamps=np.array([row['time'] for row in rows],dtype='datetime64[s]')
        eligible=np.flatnonzero(done & (stamps<=target))
        if mur_time is not None:
            eligible=eligible[stamps[eligible]==np.datetime64(mur_time,'s')]
        if not len(eligible):
            raise ValueError('No completed MUR product at the requested nonfuture time')
        i=int(eligible[np.argmax(stamps[eligible])])
        validate_window(times,target,mur_time=str(stamps[i]),mur_available_time=mur_available_time,
                         mur_support_end=mur_support_end,allow_unverified_mur=allow_unverified_mur)
        data=np.memmap(cache/'mur/sst.dat',mode='r',dtype='f4',shape=(len(rows),h,w))
        mask=ocean & np.isfinite(data[i])
        packed.update(mur=np.where(mask,data[i],np.nan).astype('f4'),mur_valid=mask,
                      mur_time=str(stamps[i]),mur_source_path=rows[i].get('path','cache'))
        if mur_available_time is not None:
            packed['mur_available_time']=mur_available_time
        if mur_support_end is not None:
            packed['mur_support_end']=mur_support_end
    return packed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True)
    p.add_argument('--target',required=True,help='UTC YYYY-MM-DDTHH:00:00')
    p.add_argument('--out',required=True)
    p.add_argument('--mur',action='store_true')
    p.add_argument('--mur-time',help='Exact product time; default is latest nominal time <= target')
    p.add_argument('--mur-available-time')
    p.add_argument('--mur-support-end')
    p.add_argument('--allow-unverified-mur',action='store_true')
    a=p.parse_args()
    packed=prepare_window(a.manifest,a.target,with_mur=a.mur,mur_time=a.mur_time,
        mur_available_time=a.mur_available_time,mur_support_end=a.mur_support_end,
        allow_unverified_mur=a.allow_unverified_mur)
    out=Path(a.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('xb') as f:
        np.savez_compressed(f,**packed)
    print(json.dumps(dict(output=str(out),shape=list(packed['observed'].shape),
        target_time=packed['target_time'],missing_hours=packed['missing_hours'].tolist(),
        valid_per_hour=packed['valid'].sum((1,2)).tolist(),mur_time=packed.get('mur_time'))),flush=True)


if __name__=='__main__':
    main()
