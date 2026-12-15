"""Execution adapter only: disjoint native candidate chunks on the two RTX4090s.

Keep the frozen source and statistical protocol untouched. Audit GPU0 replay before
adopting its output; each worker owns one non-overlapping interval and separate logs.
"""
import argparse
import ast
import datetime
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback

SOURCE=Path('E:/noiseprints-rae-results/rae_dino_100k_stream_20261121.py')
RETRY=Path('E:/noiseprints-rae-results/resume_dino100k_guard_20261121.py')
OUT=Path('D:/noiseprints-rae-results/dino100k_stream_20261121_v1')
SOURCE_SHA='c854d972917c4f81f9cbaba5e62a7271c4cc7a0823d5038f60ba5655c36faf3c'
PROTOCOL_SHA='1f8981d0cdb227d79d85224c6824cdd3212b3f17c2216df51fe9e5c59c44e3ba'
UUIDS={0:'GPU-REDACTED-A',1:'GPU-REDACTED-B'}


def source_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_job():
    assert source_sha(SOURCE)==SOURCE_SHA
    assert source_sha(OUT/'protocol.json')==PROTOCOL_SHA
    spec=importlib.util.spec_from_file_location('frozen_storage_retry',RETRY)
    retry=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(retry)
    return retry.job


def adapted_code(source):
    # Fail closed if the underlying frozen source no longer has exactly these statements.
    old="assert ids[1].strip() == UUID and torch.cuda.device_count() == 1"
    assert source.count(old)==1
    code=source.replace(old,"assert ids[GPU_INDEX].strip() == UUID and torch.cuda.device_count() == 1")
    old='    for first in range(0, N, CHUNK):'
    assert code.count(old)==1 and code.count('    for first in range(0,N,CHUNK):')==1
    code=code.replace(old,'    for first in assigned_starts():',1)
    anchor='    # Materialize two modest 100000x100 matrices, never a 100000-square matrix.'
    assert code.count(anchor)==1
    code=code.replace(anchor,'    if not wait_for_all_chunks():\n        return\n'+anchor)
    return code


def normalised_ast(code):
    return ast.dump(ast.parse(code),include_attributes=False)


def test_adapter(source):
    changed=adapted_code(source)
    reversed_code=changed.replace('ids[GPU_INDEX].strip()','ids[1].strip()').replace(
        'for first in assigned_starts():','for first in range(0, N, CHUNK):',1).replace(
        '    if not wait_for_all_chunks():\n        return\n','',1)
    assert normalised_ast(reversed_code)==normalised_ast(source)
    for split in (128,68608,99968):
        starts=list(range(0,100000,128))
        low=[i for i in starts if i<split]
        high=[i for i in starts if i>=split]
        assert not set(low)&set(high) and sorted(low+high)==starts
        assert sum(min(i+128,100000)-i for i in low+high)==100000
    compile(changed,'<audited dual execution adapter>','exec')
    return changed


def probe(job,gpu):
    import numpy as np
    import torch
    import subprocess
    ids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    assert ids[gpu].strip()==UUIDS[gpu] and torch.cuda.device_count()==1
    torch.set_num_threads(2);torch.set_grad_enabled(False)
    sys.path.insert(0,str(job.ROOT))
    import rae_multiclass_b as core
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    rae,model,make_sampler,shape,config=core.load_system('dinov2',torch)
    assert shape==job.SHAPE and config==job.CFG
    sample=make_sampler(50)
    p=job.freeze()
    query=job.load_query(p['queries'][0])
    h=torch.from_numpy(query['clean'].reshape(1,-1)).to('cuda:0',dtype=torch.float64)
    h=h/torch.linalg.vector_norm(h,dim=1)[:,None]
    results=[]
    for index in (0,37,127):
        row=job.identity(index,p['classes'])
        torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cudnn.allow_tf32=True
        eps=torch.randn((1,)+shape,generator=torch.Generator(device='cuda:0').manual_seed(row['seed']),device='cuda:0')
        z=sample(eps,torch.tensor([row['class_label']],device='cuda:0'))
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        with np.load(OUT/'chunks/000000_000128.npz') as f:
            assert job.ahash(eps[0].cpu().numpy())==str(f['eps_sha256'][index])
            assert job.ahash(z[0].cpu().numpy())==str(f['z0_sha256'][index])
            errors={}
            for name,v in (('eps',eps),('z0',z)):
                u=v.to(dtype=torch.float64).reshape(1,-1)
                u=u/torch.linalg.vector_norm(u,dim=1)[:,None]
                score=float((u@h.T)[0,0].item())
                err=abs(score-float(f[name+'_scores'][index,0]))
                assert err<1e-12
                errors[name]=err
        results.append(dict(index=index,seed=row['seed'],epsilon_and_terminal_hash_match=True,score_absolute_error=errors))
    # Full decoded/encoded query check verifies the same native pipeline on this card.
    row=p['queries'][0]
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    eps=torch.randn((1,)+shape,generator=torch.Generator(device='cuda:0').manual_seed(row['seed']),device='cuda:0')
    z=sample(eps,torch.tensor([row['class_label']],device='cuda:0'))
    pixels=rae.decode(z).clamp(0,1).mul(255).to(torch.uint8)
    enc=rae.encode(pixels.float()/255)[0].cpu().numpy()
    assert np.array_equal(z[0].cpu().numpy(),query['z0'])
    assert np.array_equal(pixels[0].permute(1,2,0).cpu().numpy(),query['pixels'])
    assert np.array_equal(enc,query['clean'])
    report=dict(checked_at=datetime.datetime.now().astimezone().isoformat(),gpu=gpu,uuid=UUIDS[gpu],
        checks=results,query_z0_pixels_encoded_bitwise_match=True,protocol_sha256=PROTOCOL_SHA,
        frozen_source_sha256=SOURCE_SHA,adapter_sha256=source_sha(Path(__file__)),
        inference='finite cross-card consistency checks only, not universal equivalence proof')
    job.save(OUT/f'dual_execution/gpu{gpu}_consistency.json',report)
    print(json.dumps(report),flush=True)


def worker(job,gpu):
    import msvcrt
    plan=job.read(OUT/'dual_execution/plan.json')
    assert plan['adapter_sha256']==source_sha(Path(__file__))
    assert plan['protocol_sha256']==PROTOCOL_SHA
    assert job.read(OUT/'dual_execution/gpu0_consistency.json')['query_z0_pixels_encoded_bitwise_match']
    split=plan['split_index']
    assert split%job.CHUNK==0 and 0<split<job.N
    workdir=OUT/f'dual_execution/gpu{gpu}'
    workdir.mkdir(parents=True,exist_ok=True)
    lock=(workdir/'worker.lock').open('a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    # GPU1 retains the original experiment-wide lock so no original launcher can run concurrently.
    master=None
    if gpu==1:
        master=(OUT/'runner.lock').open('a+b');master.seek(0)
        msvcrt.locking(master.fileno(),msvcrt.LK_NBLCK,1)
    save_original=job.save
    redirects={'runtime.json','native_consistency.json','new_identity_replay_check.json','storage_check.json'}
    def save_worker(path,value):
        if path.parent==OUT and path.name in redirects:
            path=workdir/path.name
        save_original(path,value)
    job.save=save_worker

    def aggregate(stage):
        completed=0
        committed=0
        states={}
        for marker in (OUT/'chunks').glob('*.json'):
            m=job.read(marker)
            committed+=m['last']-m['first']
        completed=committed
        for card in (0,1):
            path=OUT/f'dual_execution/gpu{card}/state.json'
            if path.exists():
                s=job.read(path);states[str(card)]=s
                if s['stage']=='generating_scoring_candidates':
                    first=s['checkpointed'];last=min(first+job.CHUNK,job.N)
                    if not (OUT/f'chunks/{first:06d}_{last:06d}.json').exists():
                        completed+=s['completed']-first
        value=dict(stage=stage,updated=datetime.datetime.now().astimezone().isoformat(),
            completed=completed,checkpointed=committed,target=job.N,query_completed=100,
            experiment_launched=True,execution='two_disjoint_GPU_ranges',workers=states,
            note='Aggregate records, not highest global candidate index; estimates need dual steady-state timing')
        assert 0<=committed<=completed<=job.N
        save_original(OUT/'state.json',value)

    def status(stage,**kw):
        value=dict(stage=stage,updated=datetime.datetime.now().astimezone().isoformat(),gpu=gpu,**kw)
        save_original(workdir/'state.json',value)
        print(json.dumps(value),flush=True)
        if gpu==1:
            if stage=='complete':
                save_original(OUT/'state.json',value)
            elif stage=='stopped_error_resume_supported':
                aggregate('dual_worker_attention_required')
            else:
                aggregate('generating_scoring_candidates_dual_gpu')
    job.status=status
    job.UUID=UUIDS[gpu]

    def assigned_starts():
        return [i for i in range(0,job.N,job.CHUNK) if (i<split)==(gpu==1)]

    def wait_for_all_chunks():
        save_original(workdir/'generation_complete.json',dict(complete=True,gpu=gpu,split_index=split))
        if gpu==0:
            status('assigned_generation_complete',experiment_launched=True)
            return False
        while True:
            missing=[i for i in range(0,job.N,job.CHUNK) if not (OUT/f'chunks/{i:06d}_{min(i+job.CHUNK,job.N):06d}.json').exists()]
            if not missing:
                aggregate('merging_and_validating_all_chunks')
                return True
            aggregate('waiting_for_other_gpu_chunks')
            time.sleep(30)
    job.GPU_INDEX=gpu
    job.assigned_starts=assigned_starts
    job.wait_for_all_chunks=wait_for_all_chunks
    code=test_adapter(inspect.getsource(job.run))
    save_original(workdir/'execution_adapter_audit.json',dict(adapter_sha256=source_sha(Path(__file__)),
        transformed_run_sha256=hashlib.sha256(code.encode()).hexdigest(),
        AST_reverse_check=True,changes=['GPU index/UUID assertion','disjoint first-generation chunk loop','wait/return before shared final merge'],
        protocol_sha256=PROTOCOL_SHA,split_index=split))
    exec(compile(code,str(Path(__file__))+'::<adapted frozen run>','exec'),job.__dict__)
    try:
        if (OUT/'summary.json').exists():
            assert job.read(OUT/'summary.json')['complete'];return
        job.run(job.freeze())
    except Exception:
        status('stopped_error_resume_supported',error=traceback.format_exc(),experiment_launched=False)
        raise
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()
        if master:
            master.seek(0);msvcrt.locking(master.fileno(),msvcrt.LK_UNLCK,1);master.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['self-test','probe','plan','worker'])
    parser.add_argument('--gpu',type=int,choices=[0,1],default=0)
    args=parser.parse_args()
    job=load_job()
    os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu)
    code=test_adapter(inspect.getsource(job.run))
    if args.action=='self-test':
        job.self_test()
        print('DUAL_ADAPTER_AST_AND_PARTITION_TEST_PASSED')
    elif args.action=='probe':
        probe(job,args.gpu)
    elif args.action=='plan':
        completed=[]
        for first in range(0,job.N,job.CHUNK):
            last=min(first+job.CHUNK,job.N)
            marker=OUT/f'chunks/{first:06d}_{last:06d}.json'
            if not marker.exists():break
            m=job.read(marker);target=marker.with_suffix('.npz')
            assert m['protocol_sha256']==PROTOCOL_SHA and m['sha256']==job.sha(target)
            completed.append(last)
        cursor=completed[-1] if completed else 0
        remaining=list(range(cursor,job.N,job.CHUNK))
        assert len(remaining)>2
        split=remaining[len(remaining)//2]
        report=dict(created=datetime.datetime.now().astimezone().isoformat(),checkpointed_before_switch=cursor,
            split_index=split,gpu1_interval=[0,split],gpu0_interval=[split,job.N],
            gpu1_remaining_records=split-cursor,gpu0_remaining_records=job.N-split,
            protocol_sha256=PROTOCOL_SHA,frozen_source_sha256=SOURCE_SHA,
            adapter_sha256=source_sha(Path(__file__)),
            note='execution-only extension authorised by user; frozen scientific parameters unchanged; no outcome-driven selection')
        target=OUT/'dual_execution/plan.json'
        assert not target.exists(),'Existing dual plan must be reused'
        job.save(target,report);print(json.dumps(report),flush=True)
    else:
        worker(job,args.gpu)


if __name__=='__main__':
    main()
