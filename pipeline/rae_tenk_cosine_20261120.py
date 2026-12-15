"""Native DINO256: independent calibration, 10240 retrieval and open-set AND."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import datetime
import numpy as np

ROOT=Path('D:/noiseprints-fuxian/analysis/rae_native')
OUT=Path('E:/noiseprints-rae-results/tenk_two_route_20261120_v1/dinov2')
DATA=Path('E:/noiseprints-rae-data/tenk_two_route_20261120_v1/dinov2')
SCRATCH=Path('E:/noiseprints-rea-scratch/tenk_two_route_20261120_v1/dinov2')
RECOVERY=Path('E:/noiseprints-rae-results/runtime_recovery_20261120')
UUID='GPU-REDACTED-B'
CFG='2e34809d03620eb2982f62eb0ebca25fb95f5a14eb371b3a7f03b730cbb0374b'
SHAPE=(768,16,16)
RESERVE=24*1024**3
SCORE_BUDGET=int(2.25*1024**3)
SCRATCH_BUDGET=10752*math.prod(SHAPE)*4
RAW_EACH=2*math.prod(SHAPE)*4+256*256*3+8192


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.json')
    for attempt in range(40):
        try:
            tmp.write_text(json.dumps(value,ensure_ascii=True,indent=2,allow_nan=False),encoding='utf-8')
            os.replace(tmp,path);return
        except PermissionError:
            if attempt==39:raise
            time.sleep(.2)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()


def status(stage,**values):
    record=dict(stage=stage,updated=datetime.datetime.now().astimezone().isoformat(),**values)
    save(OUT/'state.json',record)
    print(json.dumps(record),flush=True)


def device():
    import torch
    ids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    assert ids[1].strip()==UUID and torch.cuda.device_count()==1
    torch.set_num_threads(2);torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    return torch


def wait_ready():
    while True:
        state=read(RECOVERY/'state.json')
        if state['status']=='prerequisites_restored_pending_consistency_review':
            check=read(RECOVERY/'native_check.json')
            assert check['status']=='forward_pass_complete' and check['epsilon_hash_matches']
            assert check['config_sha256']==CFG
            # Every record below is newly generated: runtime drift never mixes old arrays into the test.
            save(OUT/'recovery_review.json',dict(check=check,decision='new uniform-runtime cohort; do not mix old raw records',
                 generation_source_sha256=sha(ROOT/'rae_multiclass_b.py'),requirements_sha256=sha(RECOVERY/'requirements_restored.txt')))
            return
        if 'failed' in state['status']:raise RuntimeError('Recovery failed: '+repr(state))
        status('waiting_for_verified_runtime',recovery=state,experiment_launched=False)
        time.sleep(30)


def walk_seeds(obj):
    if isinstance(obj,dict):
        for k,v in obj.items():
            if k=='seed' and isinstance(v,int):yield v
            else:yield from walk_seeds(v)
    elif isinstance(obj,list):
        for v in obj:yield from walk_seeds(v)


def freeze():
    target=OUT/'protocol.json'
    if target.exists():
        p=read(target);assert p['source_sha256']==sha(Path(__file__)),'Frozen runner source changed'
        assert p['calibration_source_sha256']==sha(Path(__file__).with_name('tenk_calibration_rules.py'))
        return p
    parent=Path('E:/noiseprints-rae-results/z0_fresh_confirmation_v1/protocol.json')
    old=read(parent)['systems']['dinov2']
    assert old['expected_source_config_sha256']==CFG and old['shape']==list(SHAPE)
    classes=list(dict.fromkeys(r['class_label'] for r in old['identities']['test']))
    assert len(classes)==32
    specs={'calibration':(42000000,32),'pool':(40000000,320),'open':(44000000,16)}
    # Interleaving classes makes each pool prefix exactly balanced.
    identities={split:[dict(class_label=c,seed=offset+ci*10000+j) for j in range(count) for ci,c in enumerate(classes)]
                for split,(offset,count) in specs.items()}
    allrows=sum(identities.values(),[]);seeds={r['seed'] for r in allrows}
    assert len(seeds)==len(allrows)==11776
    sources=[]
    for folder in Path('E:/noiseprints-rae-results').iterdir():
        if not folder.is_dir() or folder.name=='tenk_two_route_20261120_v1':continue
        path=folder/'protocol.json'
        if path.exists():
            historical=set(walk_seeds(read(path)))
            assert seeds.isdisjoint(historical),'New seed collides with '+str(path)
            sources.append(dict(path=str(path),sha256=sha(path),seeds_checked=len(historical)))
    p=dict(version=1,system='dinov2',native_steps=50,shape=list(SHAPE),resolution=256,
           expected_source_config_sha256=CFG,classes=classes,identities=identities,
           source_sha256=sha(Path(__file__)),calibration_source_sha256=sha(Path(__file__).with_name('tenk_calibration_rules.py')),
           historical_protocol_seed_audit=sources,parent_protocol_sha256=sha(parent),
           cohort='new uniform restored-runtime generation; historical2048 remains separate; no success-based filtering',
           metric='unpooled full cosine; float32 archived source, float64 normalization/products; TF32off scoring',
           generation='native FP32+TF32 Euler50; decode clamp*255 uint8 truncation; reencode uint8/255',
           candidate_order='j outer, class inner; nested prefixes balanced2048,4096,8192,10240; fixed first2048 queries',
           directions='score rows=candidate records, columns=image E(x); bidirectional single-route retrieval',
           calibration='NEW1024, all ordered nonmatching claims; same/cross balanced objective; targets99/99.5/100percent true retention',
           selection='per strategy minimize0.5sameFAR+0.5crossFAR subject to cal true retention; tie more retained true,lower wrong count,lower cutoff order; AND jointly searches positive-score cutoff grid',
           primary='100percent calibration true-retention operating rule;99/99.5percent sensitivity, all nine rules reported',
           joint='same candidate record eps,z0; AND thresholds; no AND ranking score, no MLP, no test-based threshold changes',
           open_set='NEW512 identities32x16 disjoint from pool/cal; compare each against all10240 wrong candidates in both directions',
           inference='wrong-claim denominator is ordered wrong pairs, not independent experiments; no cryptographic bound or identity proof',
           retention='preserve all raw records and float64 scores; delete only own reconstructible scratch after scores verified',
           resources=dict(raw_upper_bytes=11776*RAW_EACH,scratch_upper_bytes=SCRATCH_BUDGET,score_allowance_bytes=SCORE_BUDGET,
                          reserve_bytes=RESERVE,minimum_start_E_free_bytes=11776*RAW_EACH+SCRATCH_BUDGET+SCORE_BUDGET+RESERVE),
           scope='first DINO256 configuration only; other four configs remain pending, no stale100k queue')
    save(target,p);return p


def rawpath(split,row):return DATA/split/f"class_{row['class_label']}_seed_{row['seed']}.npz"


def budget(p):
    n=sum(1 for rows in p['identities'].values() for _ in rows)
    existing=sum(1 for split,rows in p['identities'].items() for r in rows if rawpath(split,r).is_file())
    DATA.mkdir(parents=True,exist_ok=True)
    need=(n-existing)*RAW_EACH+SCRATCH_BUDGET+SCORE_BUDGET+RESERVE
    free=shutil.disk_usage(DATA).free
    save(OUT/'storage_check.json',dict(free_bytes=free,remaining_upper_bytes=need,existing=existing,target=n))
    assert free>need,('E budget: raw+scratch+scores+24GiB',free,need)


def validate_record(path,row,config,torch,check_hash=True):
    with np.load(path) as f:
        assert int(f['seed'])==row['seed'] and int(f['class_label'])==row['class_label'] and int(f['steps'])==50
        assert str(f['source_config_sha256'])==config
        assert f['pixels'].shape==(256,256,3) and f['pixels'].dtype==np.uint8
        assert all(f[k].shape==SHAPE and f[k].dtype==np.float32 and np.isfinite(f[k]).all() for k in ('z0','clean'))
        if check_hash:
            eps=torch.randn((1,)+SHAPE,generator=torch.Generator(device='cuda:0').manual_seed(row['seed']),device='cuda:0')
            assert hashlib.sha256(eps[0].cpu().numpy().tobytes()).hexdigest()==str(f['eps_sha256'])


def generate(p,split):
    done=OUT/f'{split}_generation_complete.json'
    if done.exists():
        assert all(rawpath(split,r).is_file() for r in p['identities'][split]);return
    budget(p);torch=device()
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    sys.path.insert(0,str(ROOT));import rae_multiclass_b as core
    status('loading_native_generator',split=split,experiment_launched=False)
    rae,model,make_sampler,shape,config=core.load_system('dinov2',torch);sample=make_sampler(50)
    assert shape==SHAPE and config==CFG
    save(OUT/'runtime.json',dict(torch=torch.__version__,numpy=np.__version__,gpu=torch.cuda.get_device_name(0),
         config_sha256=config,requirements_sha256=sha(RECOVERY/'requirements_restored.txt'),generation_precision='native FP32+TF32'))
    rows=p['identities'][split]
    manifest=OUT/f'{split}_records.jsonl'
    for i,row in enumerate(rows):
        path=rawpath(split,row);path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            assert shutil.disk_usage(path.parent).free>RESERVE+SCRATCH_BUDGET+SCORE_BUDGET+RAW_EACH
            with torch.inference_mode():
                eps=torch.randn((1,)+SHAPE,generator=torch.Generator(device='cuda:0').manual_seed(row['seed']),device='cuda:0')
                z0=sample(eps,torch.tensor([row['class_label']],device='cuda:0'))
                pixels=rae.decode(z0).clamp(0,1).mul(255).to(torch.uint8)
                clean=rae.encode(pixels.float()/255)
                arrays=dict(z0=z0[0].float().cpu().numpy(),clean=clean[0].float().cpu().numpy(),
                            pixels=pixels[0].permute(1,2,0).cpu().numpy(),
                            eps_sha256=np.array(hashlib.sha256(eps[0].float().cpu().numpy().tobytes()).hexdigest()),
                            seed=np.array(row['seed']),class_label=np.array(row['class_label']),steps=np.array(50),
                            source_config_sha256=np.array(config))
            assert all(np.isfinite(arrays[k]).all() and arrays[k].shape==SHAPE for k in ('z0','clean'))
            tmp=path.with_suffix('.part.npz');np.savez_compressed(tmp,**arrays);os.replace(tmp,path)
        validate_record(path,row,config,torch)
        with manifest.open('a',encoding='utf-8') as f:
            f.write(json.dumps(dict(index=i,**row,path=str(path),bytes=path.stat().st_size,sha256=sha(path)))+'\n')
        status('generating',split=split,completed=i+1,target=len(rows),total_new_target=11776,experiment_launched=True,last_identity=row)
    save(done,dict(complete=True,n=len(rows),manifest_sha256=sha(manifest)))
    del rae,model,sample;gc.collect();torch.cuda.empty_cache()


def matrices(p,split):
    dest=OUT/(split+'_scores');dest.mkdir(exist_ok=True)
    marker=dest/'complete.json'
    if marker.exists():return
    torch=device()
    rows=p['identities']['calibration'] if split=='calibration' else p['identities']['pool']+p['identities']['open']
    paths=[rawpath('calibration',r) for r in rows] if split=='calibration' else [rawpath('pool',r) for r in p['identities']['pool']]+[rawpath('open',r) for r in p['identities']['open']]
    n=len(rows);dim=math.prod(SHAPE)
    SCRATCH.mkdir(parents=True,exist_ok=True);scratch=SCRATCH/f'{split}_image_float32.npy'
    assert shutil.disk_usage(SCRATCH).free>RESERVE+n*dim*4+SCORE_BUDGET,'Scoring storage budget'
    images=np.lib.format.open_memmap(scratch,mode='w+',dtype=np.float32,shape=(n,dim))
    for i,(path,r) in enumerate(zip(paths,rows)):
        with np.load(path) as f:
            assert int(f['seed'])==r['seed'] and str(f['source_config_sha256'])==CFG
            images[i]=f['clean'].reshape(-1)
        if i%128==0:status('loading_image_scratch',split=split,completed=i+1,target=n,experiment_launched=True)
    images.flush()
    needed=n*dim*8+int(1.5*1024**3)
    assert torch.cuda.mem_get_info()[0]>needed,('GPU1 free bytes for double image matrix',torch.cuda.mem_get_info()[0],needed)
    right=torch.empty((n,dim),dtype=torch.float64,device='cuda')
    for i in range(0,n,64):
        v=torch.from_numpy(np.array(images[i:i+64],copy=True)).to(device='cuda',dtype=torch.float64)
        norms=torch.linalg.vector_norm(v,dim=1,keepdim=True);assert (norms>0).all() and torch.isfinite(v).all()
        right[i:i+len(v)]=v/norms
    del v,norms
    scores={k:np.lib.format.open_memmap(dest/f'{k}.npy',mode='w+',dtype=np.float64,shape=(n,n)) for k in ('eps','z0')}
    for start in range(0,n,64):
        batch=rows[start:start+64];eps_list=[];z0_list=[]
        for r,path in zip(batch,paths[start:start+64]):
            eps=torch.randn((1,)+SHAPE,generator=torch.Generator(device='cuda:0').manual_seed(r['seed']),device='cuda:0')
            a=eps[0].cpu().numpy()
            with np.load(path) as f:
                assert hashlib.sha256(a.tobytes()).hexdigest()==str(f['eps_sha256'])
                eps_list.append(a.reshape(-1));z0_list.append(f['z0'].reshape(-1))
        for key,values in [('eps',eps_list),('z0',z0_list)]:
            left=torch.from_numpy(np.stack(values)).to(device='cuda',dtype=torch.float64)
            left/=torch.linalg.vector_norm(left,dim=1,keepdim=True)
            block=(left@right.T).cpu().numpy()
            assert np.isfinite(block).all() and np.max(np.abs(block))<=1+1e-12
            scores[key][start:start+len(batch)]=block;del left,block
        if start%256==0:
            for mm in scores.values():mm.flush()
            status('scoring_full_candidates',split=split,completed=min(start+64,n),target=n,experiment_launched=True)
    for v in scores.values():v.flush()
    # Direct CPU dot products catch orientation, normalization and indexing mistakes.
    checks=[]
    for i,j in [(0,0),(n-1,0),(1,n-1),(n//2,n//2)]:
        with np.load(paths[i]) as source,np.load(paths[j]) as image:
            b=image['clean'].astype(float).reshape(-1);b/=np.linalg.norm(b)
            eps=torch.randn((1,)+SHAPE,generator=torch.Generator(device='cuda:0').manual_seed(rows[i]['seed']),device='cuda:0')[0].cpu().numpy()
            for k,a in [('eps',eps),('z0',source['z0'])]:
                a=a.astype(float).reshape(-1);a/=np.linalg.norm(a)
                error=abs(float(a@b)-float(scores[k][i,j]));assert error<2e-12
                checks.append(dict(route=k,candidate=i,image=j,absolute_error=error))
    save(marker,dict(complete=True,n=n,rows='candidate',columns='image',precision='float64',direct_checks=checks,
                     score_sha256={k:sha(dest/f'{k}.npy') for k in scores}))
    for v in scores.values():v._mmap.close()
    del right,scores;torch.cuda.empty_cache();images._mmap.close()
    assert scratch.resolve().parent==SCRATCH.resolve() and scratch.name==f'{split}_image_float32.npy'
    scratch.unlink()


def calibrate(p):
    target=OUT/'frozen_rules.json'
    if target.exists():assert read(target)['protocol_sha256']==sha(OUT/'protocol.json');return
    import tenk_calibration_rules as rules
    folder=OUT/'calibration_scores';a=np.load(folder/'eps.npy',mmap_mode='r');b=np.load(folder/'z0.npy',mmap_mode='r')
    labels=np.array([r['class_label'] for r in p['identities']['calibration']])
    selected=[];frontiers=[]
    for strategy in ('eps','z0','and'):
        rr,ff=rules.choose(a,b,labels,strategy,(.99,.995,1.))
        for r in rr:
            r=rules.clean_rule(r);r['id']=f"{strategy}_{r['target']:g}";selected.append(r)
        frontiers.extend(rules.clean_rule(r) for r in ff)
    assert len(selected)==9
    save(OUT/'calibration_frontiers.json',frontiers)
    save(target,dict(protocol_sha256=sha(OUT/'protocol.json'),rules=selected,frozen_at=datetime.datetime.now().astimezone().isoformat(),
                    score_sha256=read(folder/'complete.json')['score_sha256']))
    status('thresholds_frozen',rules=9,experiment_launched=True)


def accepts(a,b,r):
    ea=a>=(-np.inf if r['eps_cutoff'] is None else r['eps_cutoff'])
    za=b>=(-np.inf if r['z0_cutoff'] is None else r['z0_cutoff'])
    return ea&za,ea,za


def set_summary(counts,true=None):
    n=len(counts);true=np.zeros(n,dtype=bool) if true is None else true
    return dict(queries=n,true_candidate_retained=int(true.sum()),none=int((counts==0).sum()),
                unique_correct=int(((counts==1)&true).sum()),unique_wrong=int(((counts==1)&~true).sum()),
                multiple=int((counts>1).sum()),any_wrong_accepted=int((counts-true.astype(int)>0).sum()),
                reject_all_rate=float((counts==0).mean()))


def verification(a,b,row_labels,col_labels,r,matched,prefix):
    nr,nc=a.shape
    counts_r=np.zeros(nr,dtype=np.int64);counts_c=np.zeros(nc,dtype=np.int64)
    true_pass=np.zeros(nr,dtype=bool) if matched else None
    total=dict(true=0,true_n=nr if matched else 0,same=0,same_n=0,cross=0,cross_n=0)
    overlap={k:0 for k in ('eps_only','z0_only','both','neither')}
    for i in range(0,nr,128):
        j=min(i+128,nr);aa=np.asarray(a[i:j]);bb=np.asarray(b[i:j]);m,ea,za=accepts(aa,bb,r)
        same=row_labels[i:j,None]==col_labels[None,:]
        wrong=np.ones(m.shape,dtype=bool)
        if matched:
            local=np.arange(j-i);global_ids=np.arange(i,j)
            true_pass[i:j]=m[local,global_ids];wrong[local,global_ids]=False
            total['true']+=int(true_pass[i:j].sum())
        sw=same&wrong;cw=~same
        total['same']+=int((m&sw).sum());total['cross']+=int((m&cw).sum())
        total['same_n']+=int(sw.sum());total['cross_n']+=int(cw.sum())
        counts_r[i:j]=m.sum(1);counts_c+=m.sum(0)
        for k,mask in [('eps_only',ea&~za),('z0_only',za&~ea),('both',ea&za),('neither',~ea&~za)]:overlap[k]+=int((mask&wrong).sum())
    total.update(wrong=total['same']+total['cross'],wrong_n=total['same_n']+total['cross_n'])
    total['true_rate']=total['true']/total['true_n'] if matched else None
    total['wrong_rate']=total['wrong']/total['wrong_n']
    assert sum(overlap.values())==total['wrong_n']
    np.savez_compressed(Path(str(prefix)+'.npz'),candidate_accepted_counts=counts_r,image_accepted_counts=counts_c,
                        true_pass=true_pass if matched else np.array([],dtype=bool))
    return dict(counts=total,candidate_to_image=set_summary(counts_r,true_pass),image_to_candidate=set_summary(counts_c,true_pass),
                wrong_error_intersection=overlap,rule=r['id'])


def retrieval(a,labels,prefix):
    n=len(labels);diag=np.diag(a).copy();stats={}
    for axis in ('candidate_to_image','image_to_candidate'):
        ranks=np.empty(n,dtype=np.int64);weak=np.empty(n,dtype=np.int64);winners=np.empty(n,dtype=np.int64);margins=np.empty(n)
        for i in range(0,n,128):
            end=min(i+128,n);sub=np.array(a[i:end,:] if axis=='candidate_to_image' else a[:,i:end].T,copy=True)
            d=diag[i:end];winners[i:end]=sub.argmax(1)
            sub[np.arange(end-i),np.arange(i,end)]=-np.inf
            ranks[i:end]=1+(sub>d[:,None]).sum(1);weak[i:end]=1+(sub>=d[:,None]).sum(1)
            margins[i:end]=d-sub.max(1)
        correct=winners==np.arange(n)
        stats[axis]=dict(correct=int(correct.sum()),queries=n,rate=float(correct.mean()),fixed_first2048_correct=int(correct[:2048].sum()),
                         fixed_queries=min(2048,n),minimum_margin=float(margins.min()),ties=int((weak!=ranks).sum()),
                         per_class={str(c):dict(correct=int(correct[labels==c].sum()),queries=int((labels==c).sum())) for c in dict.fromkeys(labels.tolist())})
        np.savez_compressed(Path(str(prefix)+'_'+axis+'.npz'),optimistic_rank=ranks,pessimistic_rank=weak,winner=winners,margin=margins,true_score=diag)
    return stats


def evaluate(p):
    if (OUT/'complete.json').exists():return
    frozen=read(OUT/'frozen_rules.json');assert frozen['protocol_sha256']==sha(OUT/'protocol.json')
    folder=OUT/'pool_open_scores'
    a=np.load(folder/'eps.npy',mmap_mode='r');b=np.load(folder/'z0.npy',mmap_mode='r')
    labels=np.array([r['class_label'] for r in p['identities']['pool']]);open_labels=np.array([r['class_label'] for r in p['identities']['open']])
    summaries={}
    for n in (2048,4096,8192,10240):
        dest=OUT/f'n{n}';dest.mkdir(exist_ok=True);aa=a[:n,:n];bb=b[:n,:n]
        single={key:retrieval(matrix,labels[:n],dest/key) for key,matrix in [('eps',aa),('z0',bb)]}
        results=[verification(aa,bb,labels[:n],labels[:n],r,True,dest/r['id']) for r in frozen['rules']]
        assert all(v['counts']['wrong_n']==n*(n-1) for v in results)
        value=dict(n=n,retrieval=single,verification=results,threshold_source_sha256=sha(OUT/'frozen_rules.json'))
        save(dest/'summary.json',value);summaries[str(n)]=value
        status('evaluated_nested_pool',n=n,experiment_launched=True)
    dest=OUT/'open_set';dest.mkdir(exist_ok=True);opens={}
    for direction,aa,bb,rl,cl in [
        ('open_record_to_pool_images',a[10240:,:10240],b[10240:,:10240],open_labels,labels),
        ('pool_records_to_open_images',a[:10240,10240:],b[:10240,10240:],labels,open_labels)]:
        opens[direction]=[verification(aa,bb,rl,cl,r,False,dest/(direction+'_'+r['id'])) for r in frozen['rules']]
        assert all(x['counts']['wrong_n']==512*10240 for x in opens[direction])
    save(dest/'summary.json',opens)
    save(OUT/'summary.json',dict(system='dinov2',nested=summaries,open_set=opens,limitations=p['inference']))
    save(OUT/'complete.json',dict(complete=True,system='dinov2',candidates=10240,calibration=1024,open=512,
                                protocol_sha256=sha(OUT/'protocol.json'),summary_sha256=sha(OUT/'summary.json')))
    status('complete',candidates=10240,experiment_launched=True)


def self_test():
    import tempfile
    import tenk_calibration_rules as rules
    a=np.array([[.6,.1,.8],[.2,.7,.1],[.1,.3,.9]],dtype=float)
    b=np.array([[.8,.9,.2],[.1,.8,.1],[.9,.1,.8]],dtype=float)
    r=dict(id='test',eps_cutoff=.5,z0_cutoff=.5)
    m,ea,za=accepts(a,b,r);assert np.array_equal(m,np.eye(3,dtype=bool))
    labels=np.array([0,0,1])
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'test';s=verification(a,b,labels,labels,r,True,path)
        assert s['counts']['true']==3 and s['counts']['wrong']==0 and s['counts']['wrong_n']==6
        assert s['image_to_candidate']['unique_correct']==3
        # Every query has a ranking winner even when no correct identity exists; AND may reject all.
        ss=verification(a[:1,1:],b[:1,1:],labels[:1],labels[1:],r,False,Path(td)/'open')
        assert ss['candidate_to_image']['none']==1 and ss['counts']['wrong_n']==2
        rr=retrieval(a,labels,Path(td)/'rank')
        assert rr['candidate_to_image']['correct']==2 and rr['image_to_candidate']['correct']==3
    for method in ('eps','z0','and'):
        chosen,_=rules.choose(a,b,labels,method,(1.,))
        rule=chosen[0];mm=(a>=rule['eps_cutoff'])&(b>=rule['z0_cutoff'])
        assert np.diag(mm).all()
        if method=='and':assert (~np.eye(3,dtype=bool)&mm).sum()==0
    assert set_summary(np.array([0,1,2]),np.array([False,True,True]))['unique_correct']==1
    print('SELF_TEST_OK: orientation,ranks,AND,absent-true,counts,calibration',flush=True)


def execute():
    p=freeze();budget(p)
    for split in ('calibration','pool','open'):
        if split!='calibration':assert (OUT/'frozen_rules.json').exists()
        subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--generate',split],check=True)
        if split=='calibration':
            subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--score','calibration'],check=True)
            calibrate(p)
    subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--score','pool_open'],check=True)
    evaluate(p)


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=OUT/'run.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:
        self_test();wait_ready()
        # The gate can run with Anaconda's existing NumPy; all experiment stages use the restored venv.
        subprocess.run([str(ROOT/'venv/Scripts/python.exe'),'-u',str(Path(__file__).resolve()),'--execute'],check=True)
    except Exception as e:status('failed',error=repr(e),experiment_launched=(OUT/'runtime.json').exists());raise


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('--generate',choices=['calibration','pool','open']);ap.add_argument('--score',choices=['calibration','pool_open'])
    args=ap.parse_args()
    if args.self_test:self_test()
    elif args.execute:execute()
    elif args.generate:generate(freeze(),args.generate)
    elif args.score:matrices(freeze(),args.score)
    else:run()
