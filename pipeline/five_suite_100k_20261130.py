"""Four pending native systems:10kdevelop,freeze,100query100k+sixconditions.

Both GPUs execute disjoint chunks of one native system at a time. Candidate
sampling is shared across clean/postprocessing scores, and all rawz0 retained.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import argparse
import datetime
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
from five_native_loader_20261130 import SPEC

BASE=Path('E:/XYR-RAE');SCRIPTS=BASE/'scripts'
ROOT=BASE/'results/five_suite100k_20261130_v1';DATA=BASE/'data/five_suite100k_20261130_v1'
SYSTEMS=list(SPEC)
UUIDS=['GPU-REDACTED-A','GPU-REDACTED-B']
# Exactly reuse the32class list in the verified DINO parent, not a hand-rounded substitute.
CONDITIONS=['clean','jpeg25','jpeg15','jpeg10','resize030','resize025','resize020']
DEV=10240;N=100000;Q=100;CHUNK=128

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp.json')
    for attempt in range(40):
        try:tmp.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p);return
        except PermissionError:
            if attempt==39:raise
            time.sleep(.2)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def ahash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def lock(p):
    import msvcrt
    p.parent.mkdir(parents=True,exist_ok=True);f=p.open('a+b');f.seek(0);f.write(b'0');f.flush();f.seek(0)
    msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);return f
def guard():
    assert shutil.disk_usage(BASE).free>100*1024**3,'Storage below100GiB; keep records and resume later'
def status(system,stage,**kw):
    obj=dict(stage=stage,system=system,updated=datetime.datetime.now().astimezone().isoformat(),**kw)
    save(ROOT/system/(f"gpu{kw['gpu']}_{kw.get('action','worker')}_state.json" if 'gpu' in kw else 'state.json'),obj)
    print(json.dumps(obj),flush=True)
def identity(system,split,index,classes):
    j,ci=divmod(index,32);base=200000000+SPEC[system]['slot']*20000000+(5000000 if split=='test' else 0)
    return dict(index=index,class_label=classes[ci],seed=base+ci*100000+j)
def queries(system,classes):
    selected=[]
    for ci in range(32):
        order=sorted(range(3125),key=lambda j:hashlib.sha256(f'five_suite100k_20261130_v1:{system}:{ci}:{j}'.encode()).digest())
        selected.extend(identity(system,'test',j*32+ci,classes) for j in order[:3+(ci<4)])
    return sorted(selected,key=lambda r:r['index'])
def freeze(system):
    folder=ROOT/system
    parent=read(BASE/'results/dino100k_stream_20261121_v1/protocol.json')
    classes=parent['classes'];assert len(classes)==len(set(classes))==32
    proposal=dict(version='five_suite100k_20261130_v1',system=system,shape=list(SPEC[system]['shape']),resolution=SPEC[system]['resolution'],
        classes=classes,development_records=DEV,test_candidates=N,test_image_queries=Q,queries=queries(system,classes),
        seed_rule='200000000+systemslot*20000000+splitoffset(0dev,5000000test)+class_index*100000+j',
        test_seed_start=200000000+SPEC[system]['slot']*20000000+5000000,
        native_steps=50,metric='fullcosine,no pooling',generation='FP32TF32 native,batch1;clamp*255 uint8truncation',
        scoring='FP64norm/dot,TF32off',conditions=CONDITIONS,
        development='10240fresh records;all orderedwrong pairs;no testqueries used;no512absent or MLP',
        selection='finitegrid of lowest257true scores and194quantiles perbranch;maximize true withzero devwrong;tie lowerEPS then lowerZ0;finitecutoffs only',
        cutoff_grid_quantiles=np.unique(np.r_[np.linspace(0,.02,129),np.linspace(.025,1,65)]).tolist(),
        ties='largesttrue then lowereps then lowerz',
        main_evaluation='same frozencomponent cutoffs:eps,z0,AND;true/wrongaccepts and unique-correctqueries;Top1auxiliary',
        true_per_condition=100,wrong_per_condition=9999900,AND_ranking=None,
        source_sha256=sha(Path(__file__)),loader_sha256=sha(SCRIPTS/'five_native_loader_20261130.py'),
        assets_manifest_sha256=sha(SCRIPTS/'five_assets_manifest_20261130.json'),
        storage=str(BASE),GPUs=UUIDS,raw_retention='all developmentrawz0/h/pixels;alltestcandidatez0;100queryz0/h/pixels+6transformedh/pixels;all scores',
        no_absent_expansion=True,limitations=['shared100queries acrossconditions;not700independent images',
        'finite empirical errors;notcryptographicbound','freshuniform restoredruntime cohort;do notmix oldSSDdata',
        'developmentgrid refinement excludes obsolete1024rules;does not claim identical gridshape toDINO454x455'])
    devseeds={identity(system,'dev',i,classes)['seed'] for i in range(DEV)}
    testseeds={identity(system,'test',i,classes)['seed'] for i in range(N)}
    assert len(devseeds)==DEV and len(testseeds)==N and devseeds.isdisjoint(testseeds)
    assert len(proposal['queries'])==100 and len({r['index'] for r in proposal['queries']})==100
    path=folder/'protocol.json'
    if path.exists():assert read(path)==proposal,'Frozen code/config changed'
    else:save(path,proposal)
    return proposal
def device(gpu):
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[gpu]
    import torch
    assert torch.cuda.device_count()==1
    ids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    assert ids[gpu].strip()==UUIDS[gpu]
    torch.set_num_threads(2);torch.set_grad_enabled(False)
    return torch
def transform(px,c):
    from PIL import Image
    from torchvision import transforms
    img=Image.fromarray(px).convert('RGB')
    if c.startswith('jpeg'):
        buf=io.BytesIO();img.save(buf,format='JPEG',quality=int(c[4:]));buf.seek(0);return np.array(Image.open(buf).convert('RGB'))
    scale={'resize030':.30,'resize025':.25,'resize020':.20}[c]
    small=transforms.Resize((max(1,int(img.height*scale)),max(1,int(img.width*scale))))(img)
    return np.array(transforms.Resize((img.height,img.width))(small))
def load_native(system,torch):
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    from five_native_loader_20261130 import load
    rae,sample,info=load(system,torch)
    return rae,sample,info
def native(row,shape,rae,sample,torch,image=True):
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    e=torch.randn((1,)+shape,generator=torch.Generator(device='cuda:0').manual_seed(row['seed']),device='cuda:0')
    z=sample(e,torch.tensor([row['class_label']],device='cuda:0'))
    value=dict(eps=e,z0=z)
    if image:
        px=rae.decode(z).clamp(0,1).mul(255).to(torch.uint8)
        value.update(pixels=px[0].permute(1,2,0).cpu().numpy(),clean=rae.encode(px.float()/255)[0].float().cpu().numpy())
    return value
def raw_record(path,row,v,info):
    z=v['z0'][0].float().cpu().numpy();e=v['eps'][0].float().cpu().numpy()
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.part.npz')
    np.savez_compressed(tmp,z0=z,clean=v['clean'],pixels=v['pixels'],seed=np.array(row['seed']),class_label=np.array(row['class_label']),
         config_sha256=np.array(info['config_sha256']),eps_sha256=np.array(ahash(e)),z0_sha256=np.array(ahash(z)),clean_sha256=np.array(ahash(v['clean'])))
    os.replace(tmp,path)
def checked_record(path,row,shape):
    with np.load(path) as f:
        assert int(f['seed'])==row['seed'] and int(f['class_label'])==row['class_label']
        out={k:f[k].copy() for k in ('z0','clean','pixels','eps_sha256','z0_sha256','clean_sha256')}
    for k in ('z0','clean'):
        assert out[k].shape==shape and out[k].dtype==np.float32 and np.isfinite(out[k]).all()
        assert ahash(out[k])==str(out[k+'_sha256'])
    return out
def generate_dev(system,gpu):
    p=freeze(system);folder=ROOT/system;shape=tuple(p['shape']);torch=device(gpu)
    if (folder/f'dev_gpu{gpu}_complete.json').exists():return
    status(system,'loading_dev_native',gpu=gpu,action='dev')
    rae,sample,info=load_native(system,torch)
    row=identity(system,'dev',0,p['classes']);a=native(row,shape,rae,sample,torch);b=native(row,shape,rae,sample,torch)
    assert all(np.array_equal(a[k],b[k]) for k in ('pixels','clean'))
    assert torch.equal(a['eps'],b['eps']) and torch.equal(a['z0'],b['z0'])
    fingerprints={k:ahash(a[k]) for k in ('pixels','clean')}
    fingerprints.update(eps=ahash(a['eps'][0].cpu().numpy()),z0=ahash(a['z0'][0].cpu().numpy()))
    save(folder/f'gpu{gpu}_native_fingerprint.json',dict(info=info,fingerprints=fingerprints,repeated_bitwise=True,row=row))
    del a,b
    start=gpu*(DEV//2);stop=(gpu+1)*(DEV//2);manifest=[];tic=time.monotonic();fresh=0
    for i in range(start,stop):
        row=identity(system,'dev',i,p['classes']);path=DATA/system/'dev'/f'{i:05d}.npz'
        if not path.exists():
            guard();v=native(row,shape,rae,sample,torch);raw_record(path,row,v,info);del v;fresh+=1
        checked_record(path,row,shape)
        manifest.append(dict(**row,path=str(path),sha256=sha(path)))
        if (i+1)%16==0:
            status(system,'generating_development',gpu=gpu,action='dev',completed=i-start+1,target=stop-start,seconds_per_new=(time.monotonic()-tic)/max(1,fresh))
    save(folder/f'dev_gpu{gpu}_complete.json',dict(complete=True,n=len(manifest),records=manifest))
def score_dev(system,gpu):
    p=freeze(system);folder=ROOT/system;dim=int(np.prod(p['shape']));torch=device(gpu)
    marker=folder/f'dev_scores_gpu{gpu}_complete.json'
    if marker.exists():return
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    first=gpu*(DEV//2);last=(gpu+1)*(DEV//2);count=last-first
    folder.joinpath('development_scores').mkdir(exist_ok=True)
    matrices={k:np.lib.format.open_memmap(folder/'development_scores'/f'{k}_gpu{gpu}.npy',mode='w+',dtype=np.float64,shape=(count,DEV)) for k in ('eps','z0')}
    # Right tiles fit the512system in24GB; generation is a separateprocess and has released model memory.
    for col in range(0,DEV,1024):
        stop=min(col+1024,DEV);parts=[]
        for i in range(col,stop):
            with np.load(DATA/system/'dev'/f'{i:05d}.npz') as f:parts.append(f['clean'].reshape(-1).copy())
        right=torch.from_numpy(np.stack(parts)).to('cuda:0',dtype=torch.float64);del parts
        norms=torch.linalg.vector_norm(right,dim=1);assert bool((norms>0).all())
        right=(right/norms[:,None]).T.contiguous()
        for i in range(first,last,64):
            end=min(i+64,last);noise=[];terminal=[]
            for index in range(i,end):
                row=identity(system,'dev',index,p['classes'])
                e=torch.randn(tuple(p['shape']),generator=torch.Generator(device='cuda:0').manual_seed(row['seed']),device='cuda:0')
                with np.load(DATA/system/'dev'/f'{index:05d}.npz') as f:
                    assert ahash(e.cpu().numpy())==str(f['eps_sha256']);terminal.append(f['z0'].reshape(-1).copy())
                noise.append(e.reshape(-1))
            for key,v in [('eps',torch.stack(noise).to(dtype=torch.float64)),('z0',torch.from_numpy(np.stack(terminal)).to('cuda:0',dtype=torch.float64))]:
                norm=torch.linalg.vector_norm(v,dim=1)
                scores=((v/norm[:,None])@right).cpu().numpy()
                assert np.isfinite(scores).all()
                matrices[key][i-first:end-first,col:stop]=scores
                if col==0 and i==first:
                    with np.load(DATA/system/'dev'/'00000.npz') as f:h=f['clean'].reshape(-1).astype(np.float64)
                    x=v[0].cpu().numpy();cpu=float(x@h/np.linalg.norm(x)/np.linalg.norm(h))
                    assert abs(cpu-float(scores[0,0]))<1e-10
            del v,noise,terminal,scores
        del right
        for m in matrices.values():m.flush()
        status(system,'scoring_development',gpu=gpu,action='devscores',columns_complete=stop,column_target=DEV,candidate_rows=count)
    for m in matrices.values():m.flush()
    save(marker,dict(complete=True,first=first,last=last,score_sha256={k:sha(folder/'development_scores'/f'{k}_gpu{gpu}.npy') for k in matrices}))
def hist(a,b,te,tz,mask):
    x=np.searchsorted(te,a[mask],side='right')-1;y=np.searchsorted(tz,b[mask],side='right')-1
    return np.bincount(x*len(tz)+y,minlength=len(te)*len(tz)).reshape(len(te),len(tz))
def survive(h):return h[::-1,::-1].cumsum(0).cumsum(1)[::-1,::-1]
def calibrate(system):
    p=freeze(system);folder=ROOT/system
    if (folder/'frozen_thresholds.json').exists():return
    arrays=[{k:np.load(folder/'development_scores'/f'{k}_gpu{g}.npy',mmap_mode='r') for k in ('eps','z0')} for g in (0,1)]
    half=DEV//2
    diag={k:np.r_[arrays[0][k][np.arange(half),np.arange(half)],arrays[1][k][np.arange(half),np.arange(half,DEV)]] for k in ('eps','z0')}
    cut={k:np.unique(np.r_[-np.inf,np.sort(a)[:257],np.quantile(a,p['cutoff_grid_quantiles']),np.inf]) for k,a in diag.items()}
    te,tz=cut['eps'],cut['z0'];hp,hs,hc=[np.zeros((len(te),len(tz)),np.int64) for _ in range(3)]
    labels=np.array([p['classes'][i%32] for i in range(DEV)])
    for g,arr in enumerate(arrays):
        for row in range(0,half,64):
            end=min(row+64,half);a,b=[np.asarray(arr[k][row:end]) for k in ('eps','z0')]
            pos=np.zeros(a.shape,bool);pos[np.arange(end-row),np.arange(g*half+row,g*half+end)]=True
            same=labels[g*half+row:g*half+end,None]==labels[None,:]
            hp+=hist(a,b,te,tz,pos);hs+=hist(a,b,te,tz,same&~pos);hc+=hist(a,b,te,tz,~same)
        status(system,'calibration_grid_scan',row_shards_complete=g+1)
    true,same,cross=[survive(h) for h in (hp,hs,hc)];wrong=same+cross
    assert true[0,0]==DEV and wrong[0,0]==DEV*(DEV-1)
    eligible=np.argwhere((wrong==0)&(true>0)&np.isfinite(te)[:,None]&np.isfinite(tz)[None,:])
    assert len(eligible),'No finitezero-devwrong operatingpoint; preserve scientifically and inspect, neverloosen basedontest'
    i,j=min(eligible.tolist(),key=lambda ij:(-int(true[tuple(ij)]),float(te[ij[0]]),float(tz[ij[1]])))
    np.savez_compressed(folder/'development_grid_counts.npz',eps_cutoffs=te,z0_cutoffs=tz,true=true,same=same,cross=cross)
    save(folder/'frozen_thresholds.json',dict(frozen=datetime.datetime.now().astimezone().isoformat(),
        eps_cutoff=float(te[i]),z0_cutoff=float(tz[j]),development_true=int(true[i,j]),development_true_n=DEV,
        development_wrong=int(wrong[i,j]),development_wrong_n=DEV*(DEV-1),grid_shape=[len(te),len(tz)],
        selection=p['selection'],grid_sha256=sha(folder/'development_grid_counts.npz'),test_started=False))
def prepare_queries(system):
    p=freeze(system);folder=ROOT/system;shape=tuple(p['shape']);torch=device(0)
    assert (folder/'frozen_thresholds.json').exists()
    marker=folder/'test_queries_complete.json'
    if marker.exists():return
    rae,sample,info=load_native(system,torch);manifest=[]
    for qi,row in enumerate(p['queries']):
        path=DATA/system/'queries'/f"{row['index']:06d}.npz"
        if not path.exists():
            v=native(row,shape,rae,sample,torch);raw_record(path,row,v,info);del v
        original=checked_record(path,row,shape);extra=path.with_name(path.stem+'_transforms.npz')
        if not extra.exists():
            px=np.stack([transform(original['pixels'],c) for c in CONDITIONS[1:]])
            hs=[]
            for im in px:
                t=torch.from_numpy(im.copy()).permute(2,0,1).unsqueeze(0).to('cuda:0',dtype=torch.float32)/255
                hs.append(rae.encode(t)[0].float().cpu().numpy())
            tmp=extra.with_suffix('.part.npz');np.savez_compressed(tmp,pixels=px,encoded=np.stack(hs),parent_sha256=np.array(sha(path)));os.replace(tmp,extra)
        with np.load(extra) as f:
            assert str(f['parent_sha256'])==sha(path) and f['encoded'].shape==(6,)+shape
        manifest.append(dict(**row,raw_sha256=sha(path),transforms_sha256=sha(extra)))
        status(system,'preparing100_queries_and_six_transforms',query_completed=qi+1,query_target=Q)
    save(marker,dict(complete=True,records=manifest,thresholds_sha256=sha(folder/'frozen_thresholds.json')))
def generate_test(system,gpu):
    p=freeze(system);folder=ROOT/system;shape=tuple(p['shape']);torch=device(gpu)
    assert (folder/'frozen_thresholds.json').exists() and (folder/'test_queries_complete.json').exists()
    rae,sample,info=load_native(system,torch)
    query=p['queries'][0];ref=checked_record(DATA/system/'queries'/f"{query['index']:06d}.npz",query,shape)
    values=native(query,shape,rae,sample,torch)
    assert np.array_equal(values['z0'][0].cpu().numpy(),ref['z0']) and np.array_equal(values['clean'],ref['clean'])
    assert np.array_equal(values['pixels'],ref['pixels']) and ahash(values['eps'][0].cpu().numpy())==str(ref['eps_sha256'])
    save(folder/f'test_gpu{gpu}_replay.json',dict(bitwise_all_four=True,info=info));del values
    images=torch.empty((7*Q,int(np.prod(shape))),dtype=torch.float64,device='cuda:0')
    manifest=read(folder/'test_queries_complete.json')['records']
    for qi,row in enumerate(p['queries']):
        path=DATA/system/'queries'/f"{row['index']:06d}.npz";extra=path.with_name(path.stem+'_transforms.npz')
        assert sha(path)==manifest[qi]['raw_sha256'] and sha(extra)==manifest[qi]['transforms_sha256']
        with np.load(path) as f:images[qi]=torch.from_numpy(f['clean'].copy().reshape(-1)).to('cuda:0',dtype=torch.float64)
        with np.load(extra) as f:
            for ci,h in enumerate(f['encoded']):images[(ci+1)*Q+qi]=torch.from_numpy(h.reshape(-1).copy()).to('cuda:0',dtype=torch.float64)
    norms=torch.linalg.vector_norm(images,dim=1);assert bool((norms>0).all());images=(images/norms[:,None]).T.contiguous()
    qmap={r['index']:r for r in p['queries']};starts=list(range(0,N,CHUNK));assigned=starts[:len(starts)//2] if gpu==0 else starts[len(starts)//2:]
    tic=time.monotonic();fresh=0
    for first in assigned:
        last=min(first+CHUNK,N);tag=f'{first:06d}_{last:06d}'
        target=folder/'test_chunks'/f'{tag}.npz';raw=DATA/system/'test_terminals'/f'{tag}.npy';meta=target.with_suffix('.json')
        if meta.exists():
            m=read(meta);assert m['thresholds_sha256']==sha(folder/'frozen_thresholds.json') and sha(target)==m['scores_sha256'] and sha(raw)==m['z0_sha256'];continue
        guard();aa=[];bb=[];zrows=[];eh=[];zh=[]
        for index in range(first,last):
            row=identity(system,'test',index,p['classes'])
            if index in qmap:
                record=checked_record(DATA/system/'queries'/f'{index:06d}.npz',row,shape)
                e=torch.randn((1,)+shape,generator=torch.Generator(device='cuda:0').manual_seed(row['seed']),device='cuda:0')
                assert ahash(e[0].cpu().numpy())==str(record['eps_sha256'])
                z=torch.from_numpy(record['z0']).unsqueeze(0).to('cuda:0')
            else:
                v=native(row,shape,rae,sample,torch,image=False);e,z=v['eps'],v['z0']
            z_np=z[0].cpu().numpy();zrows.append(z_np.copy());eh.append(ahash(e[0].cpu().numpy()));zh.append(ahash(z_np))
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            for vec,dest in [(e,aa),(z,bb)]:
                u=vec.reshape(1,-1).to(dtype=torch.float64);norm=torch.linalg.vector_norm(u,dim=1)
                scores=((u/norm[:,None])@images)[0].cpu().numpy().reshape(7,Q)
                assert np.isfinite(scores).all();dest.append(scores)
            fresh+=1
            if (index+1)%16==0:status(system,'generating100k_scoring_clean_and_six',gpu=gpu,action='test',last_index=index+1,records_this_run=fresh,assigned_records=sum(min(a+128,N)-a for a in assigned),seconds_per_record=(time.monotonic()-tic)/fresh)
        raw.parent.mkdir(parents=True,exist_ok=True);tmp=raw.with_suffix('.part.npy');np.save(tmp,np.stack(zrows));os.replace(tmp,raw)
        target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_suffix('.part.npz')
        np.savez(tmp,indices=np.arange(first,last),eps_scores=np.stack(aa),z0_scores=np.stack(bb),eps_sha256=np.array(eh),z0_sha256=np.array(zh))
        os.replace(tmp,target)
        save(meta,dict(first=first,last=last,scores_sha256=sha(target),z0_sha256=sha(raw),thresholds_sha256=sha(folder/'frozen_thresholds.json'),gpu=gpu,config_sha256=info['config_sha256']))
        status(system,'test_chunk_committed',gpu=gpu,action='test',last_index=last,records_this_run=fresh)
    save(folder/f'test_gpu{gpu}_complete.json',dict(complete=True,chunks=len(assigned),gpu=gpu))
def evaluate(a,b,truth,labels,qlabels,rule):
    q=np.arange(len(truth));pos=np.zeros(a.shape,bool);pos[truth,q]=True;same=labels[:,None]==qlabels[None,:];result={}
    for key,mask in [('eps',a>=rule['eps_cutoff']),('z0',b>=rule['z0_cutoff']),('and',(a>=rule['eps_cutoff'])&(b>=rule['z0_cutoff']))]:
        tp=mask[truth,q];wrong=mask&~pos;counts=wrong.sum(0)
        r=dict(true=int(tp.sum()),true_n=len(truth),wrong=int(counts.sum()),wrong_n=int(wrong.size-len(truth)),
          same_wrong=int((wrong&same).sum()),cross_wrong=int((wrong&~same).sum()),query_unique_correct=int((tp&(mask.sum(0)==1)).sum()),
          any_wrong_queries=int((counts>0).sum()),true_rejected_query_columns=np.flatnonzero(~tp).tolist(),wrong_accepts_by_query=counts.tolist())
        if key!='and':
            matrix=a if key=='eps' else b;r['image_to_record_top1']=int((matrix.argmax(0)==truth).sum())
        result[key]=r
    return result
def finalize(system):
    p=freeze(system);folder=ROOT/system;rule=read(folder/'frozen_thresholds.json')
    if (folder/'summary.json').exists():return
    assert all(read(folder/f'test_gpu{g}_complete.json')['complete'] for g in (0,1))
    labels=np.array([p['classes'][i%32] for i in range(N)]);qlabels=np.array([r['class_label'] for r in p['queries']]);truth=np.array([r['index'] for r in p['queries']]);reports={}
    for ci,c in enumerate(CONDITIONS):
        dest=folder/c;dest.mkdir(exist_ok=True)
        arrays={k:np.lib.format.open_memmap(dest/f'{k}_scores.npy',mode='w+',dtype=np.float64,shape=(N,Q)) for k in ('eps','z0')}
        for first in range(0,N,CHUNK):
            last=min(first+CHUNK,N);target=folder/'test_chunks'/f'{first:06d}_{last:06d}.npz';m=read(target.with_suffix('.json'))
            assert sha(target)==m['scores_sha256']
            with np.load(target) as f:
                assert np.array_equal(f['indices'],np.arange(first,last))
                for k in arrays:arrays[k][first:last]=f[k+'_scores'][:,ci,:]
        for a in arrays.values():a.flush();assert np.isfinite(a).all()
        counts=evaluate(arrays['eps'],arrays['z0'],truth,labels,qlabels,rule)
        report=dict(condition=c,thresholds=rule,results=counts,score_sha256={k:sha(dest/f'{k}_scores.npy') for k in arrays})
        save(dest/'summary.json',report);reports[c]=report;del arrays
    # Allterminalarrays and every individual candidate hash are verified before marking scientific completion.
    for first in range(0,N,CHUNK):
        last=min(first+CHUNK,N);tag=f'{first:06d}_{last:06d}';target=folder/'test_chunks'/f'{tag}.npz';m=read(target.with_suffix('.json'))
        raw=DATA/system/'test_terminals'/f'{tag}.npy';assert sha(raw)==m['z0_sha256']
        z=np.load(raw,mmap_mode='r')
        with np.load(target) as f:assert all(ahash(z[j])==str(f['z0_sha256'][j]) for j in range(last-first))
    save(folder/'summary.json',dict(complete=True,completed=datetime.datetime.now().astimezone().isoformat(),system=system,
         protocol_sha256=sha(folder/'protocol.json'),thresholds=rule,candidate_records=N,independent_query_images=Q,
         results=reports,all_terminal_hashes_verified=True,conditions=CONDITIONS,
         evidence_boundary=p['limitations'],closed_set_only=True))
    status(system,'complete',candidates=N,queries=Q,conditions=7)
def self_test():
    a=np.array([[.8,.1],[.2,.7],[.7,.2]]);b=np.array([[.9,.1],[.1,.9],[.1,.8]])
    r=evaluate(a,b,np.array([0,1]),np.array([0,1,0]),np.array([0,1]),dict(eps_cutoff=.5,z0_cutoff=.5))
    assert r['eps']['wrong']==1 and r['and']['true']==2 and r['and']['wrong']==0
    te=np.array([-np.inf,.2,.5,.8,np.inf]);tz=te.copy();mask=np.ones(a.shape,bool);h=survive(hist(a,b,te,tz,mask))
    for i,x in enumerate(te):
        for j,y in enumerate(tz):assert h[i,j]==int(((a>=x)&(b>=y)).sum())
    for system in SYSTEMS:
        ids=[identity(system,'dev',i,list(range(32)))['seed'] for i in range(DEV)]
        assert len(ids)==len(set(ids))==DEV
        q=queries(system,list(range(32)));assert len(q)==100 and len({r['index'] for r in q})==100
    assert sorted(list(range(0,N,CHUNK))[:391]+list(range(0,N,CHUNK))[391:])==list(range(0,N,CHUNK))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['self-test','freeze','dev','devscores','calibrate','queries','test','finalize']);ap.add_argument('--system',choices=SYSTEMS);ap.add_argument('--gpu',type=int,choices=[0,1]);args=ap.parse_args();self_test()
    if args.action=='self-test':print('FIVE_SUITE_SELF_TEST_OK');return
    assert args.system
    f=lock(ROOT/args.system/f'{args.action}_{args.gpu}.lock')
    try:
        if args.action=='freeze':freeze(args.system)
        elif args.action=='dev':generate_dev(args.system,args.gpu)
        elif args.action=='devscores':score_dev(args.system,args.gpu)
        elif args.action=='calibrate':calibrate(args.system)
        elif args.action=='queries':prepare_queries(args.system)
        elif args.action=='test':generate_test(args.system,args.gpu)
        else:finalize(args.system)
    except Exception:
        status(args.system,'stopped_error_resume_supported',action=args.action,**({'gpu':args.gpu} if args.gpu is not None else {}),error=traceback.format_exc());raise
    finally:
        import msvcrt
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1);f.close()
if __name__=='__main__':main()
