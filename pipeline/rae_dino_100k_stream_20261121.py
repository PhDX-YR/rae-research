"""Frozen DINO256: 100 new image queries versus 100000 native candidate records.

Stream non-query terminal arrays; preserve all scores and source hashes for replay.
No training, downloads, historical data deletion or outcome-driven threshold changes.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '2'
import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np

ROOT = Path('D:/noiseprints-fuxian/analysis/rae_native')
OUT = Path('D:/noiseprints-rae-results/dino100k_stream_20261121_v1')
DEV = Path('E:/noiseprints-rae-results/tenk_two_route_20261120_v1/dinov2')
SOURCE = Path(__file__).resolve()
CFG = '2e34809d03620eb2982f62eb0ebca25fb95f5a14eb371b3a7f03b730cbb0374b'
UUID = 'GPU-REDACTED-B'
SHAPE = (768, 16, 16)
N, Q, CHUNK = 100000, 100, 128
RESERVE = 24 * 1024**3
ALLOWANCE = 2 * 1024**3


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.json')
    for attempt in range(40):
        try:
            tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(.2)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def ahash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def status(stage, **kw):
    value = dict(stage=stage, updated=datetime.datetime.now().astimezone().isoformat(), **kw)
    save(OUT / 'state.json', value)
    print(json.dumps(value), flush=True)


def identity(index, classes):
    j, ci = divmod(index, 32)
    return dict(index=index, class_label=classes[ci], seed=80000000 + ci * 100000 + j)


def queries(classes):
    selected = []
    for ci in range(32):
        order = sorted(range(3125), key=lambda j: hashlib.sha256(
            f'dino100k_stream_20261121_v1:{ci}:{j}'.encode()).digest())
        selected.extend(identity(j * 32 + ci, classes) for j in order[:3 + (ci < 4)])
    return sorted(selected, key=lambda r: r['index'])


def walk_seeds(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == 'seed' and isinstance(v, int):
                yield v
            else:
                yield from walk_seeds(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_seeds(v)


def choose_grid(grid):
    t = grid['true']
    w = grid['same'] + grid['cross']
    eligible = np.flatnonzero((w == 0) & (t > 0))
    assert len(eligible)
    # Fixed tie order: most retained real pairs, then smaller epsilon and z0 cutoffs.
    best = min(eligible, key=lambda k: (-int(t.ravel()[k]),
        float(grid['eps_cutoffs'][np.unravel_index(k, t.shape)[0]]),
        float(grid['z0_cutoffs'][np.unravel_index(k, t.shape)[1]])))
    i, j = np.unravel_index(best, t.shape)
    return dict(eps_cutoff=float(grid['eps_cutoffs'][i]), z0_cutoff=float(grid['z0_cutoffs'][j]),
                development_true=int(t[i, j]), development_wrong=int(w[i, j]))


def freeze():
    path = OUT / 'protocol.json'
    if path.exists():
        p = read(path)
        assert p['runner_sha256'] == sha(SOURCE), 'Frozen source changed'
        assert p['native_loader_sha256'] == sha(ROOT / 'rae_multiclass_b.py')
        assert p['development_grid_sha256'] == sha(DEV / 'threshold_curve_20261121/grid_counts.npz')
        return p
    parent = read(DEV / 'protocol.json')
    classes = parent['classes']
    assert len(set(classes)) == 32
    seeds = {identity(i, classes)['seed'] for i in range(N)}
    assert len(seeds) == N
    audits = []
    for base in (Path('D:/noiseprints-rae-results'), Path('E:/noiseprints-rae-results')):
        if not base.exists():
            continue
        for folder in base.iterdir():
            old = folder / 'protocol.json'
            if folder.is_dir() and old.is_file() and old != path:
                historical = set(walk_seeds(read(old)))
                assert seeds.isdisjoint(historical), str(old)
                audits.append(dict(path=str(old), sha256=sha(old), explicit_seeds_checked=len(historical)))
    grid_path = DEV / 'threshold_curve_20261121/grid_counts.npz'
    with np.load(grid_path) as g:
        rule = choose_grid(g)
        grid_shape = list(g['true'].shape)
    assert rule['development_true'] == 10239 and rule['development_wrong'] == 0
    q = queries(classes)
    assert len(q) == len({r['index'] for r in q}) == Q
    ih = hashlib.sha256()
    for i in range(N):
        ih.update((json.dumps(identity(i, classes), sort_keys=True, separators=(',', ':')) + '\n').encode())
    p = dict(created=datetime.datetime.now().astimezone().isoformat(), system='dinov2_native256',
        classes=classes, pool_size=N, query_count=Q, shape=list(SHAPE), steps=50, sampler='native Euler',
        seed_formula='index=j*32+ci; seed=80000000+ci*100000+j; ci=0..31,j=0..3124',
        identity_manifest_sha256=ih.hexdigest(), queries=q,
        query_selection='3 per class, 4 for first four classes; j sorted by SHA256(version:ci:j), no outcome filtering',
        historical_explicit_seed_audits=audits,
        expected_config_sha256=CFG, native_loader_sha256=sha(ROOT / 'rae_multiclass_b.py'),
        runner_sha256=sha(SOURCE), development_protocol_sha256=sha(DEV / 'protocol.json'),
        development_grid_sha256=sha(grid_path), grid_shape=grid_shape,
        threshold_selection='among finite prereported grid pairs with zero development wrong accepts, maximize real accepts; tie lower epsilon cutoff, then lower z0 cutoff',
        thresholds=rule, development_real_denominator=10240, development_wrong_denominator=104847360,
        evaluation='thresholds frozen before all new data; report epsilon-only,z0-only,AND using the same component cutoffs; AND has no ranking score',
        direction='100 new image queries versus the same 100000 new candidate records; one true record per image',
        wrong_denominator=Q*(N-1), true_denominator=Q,
        absent_check='also remove each true record from its query candidate list; 100 conditional true-absent checks, not 100 extra independent images',
        precision='FP32 TF32 native generation; uint8 truncation decode/reencode; FP64 cosine normalization/products, TF32off scoring',
        retention='all full FP64 scores, seeds/classes, per-candidate epsilon and z0 SHA256; 100 query z0/E(x)/pixels fully archived. Other z0 arrays streamed in RAM and require replay for new measurements.',
        storage='D drive 2GiB allowance; require both volume and thin pool remaining >=24GiB plus allowance at start; periodic guard; no historical deletion',
        resource_scope='GPU1 only, native existing environment/models; no MLP and no stale100k queue',
        inference='finite empirical study with shared queries; zero observed wrong accepts is not a cryptographic probability bound')
    save(path, p)
    return p


def guard(start=False):
    code = "$ProgressPreference='SilentlyContinue'; Get-StoragePool -IsPrimordial $false | Select Size,AllocatedSize | ConvertTo-Json -Compress"
    raw = subprocess.check_output(['powershell', '-NoProfile', '-Command', code], text=True)
    pools = json.loads(raw.lstrip('\ufeff'))
    pools = pools if isinstance(pools, list) else [pools]
    assert len(pools) == 1, 'Reassess pool mapping before writing'
    physical = min(int(p['Size']) - int(p['AllocatedSize']) for p in pools)
    volume = shutil.disk_usage(OUT).free
    minimum = RESERVE + (ALLOWANCE if start else 0)
    save(OUT / 'storage_check.json', dict(checked=datetime.datetime.now().astimezone().isoformat(),
         D_volume_free_bytes=volume, pool_unallocated_bytes=physical, minimum_bytes=minimum))
    assert min(volume, physical) > minimum, 'Storage guard stopped; keep existing results and resume after freeing space'


def qpath(row):
    return OUT / 'queries' / f"query_{row['index']:06d}.npz"


def load_query(row):
    with np.load(qpath(row)) as f:
        assert int(f['seed']) == row['seed'] and int(f['class_label']) == row['class_label']
        assert str(f['config_sha256']) == CFG
        arrays = {k: f[k].copy() for k in ('z0', 'clean', 'pixels')}
        assert arrays['pixels'].shape == (256, 256, 3) and arrays['pixels'].dtype == np.uint8
        for k in ('z0', 'clean'):
            assert arrays[k].dtype == np.float32 and arrays[k].shape == SHAPE and np.isfinite(arrays[k]).all()
        assert ahash(arrays['z0']) == str(f['z0_sha256'])
        assert ahash(arrays['clean']) == str(f['clean_sha256'])
        return arrays


def evaluate(a, b, truth, labels, query_labels, rule):
    assert a.shape == b.shape == (len(labels), len(truth))
    assert np.isfinite(a).all() and np.isfinite(b).all()
    q = np.arange(len(truth))
    pos = np.zeros(a.shape, bool)
    pos[truth, q] = True
    same = np.asarray(labels)[:, None] == np.asarray(query_labels)[None, :]
    result = {}
    for strategy, mask in [('eps', a >= rule['eps_cutoff']), ('z0', b >= rule['z0_cutoff']),
                           ('and', (a >= rule['eps_cutoff']) & (b >= rule['z0_cutoff']))]:
        tp = mask[truth, q]
        wrong = mask & ~pos
        counts = wrong.sum(0)
        total = mask.sum(0)
        value = dict(true=int(tp.sum()), true_n=len(truth), wrong=int(wrong.sum()), wrong_n=int(wrong.size-len(truth)),
            same_wrong=int((wrong & same).sum()), cross_wrong=int((wrong & ~same).sum()),
            query_unique_correct=int((tp & (total == 1)).sum()), query_multiple=int((total > 1).sum()),
            query_none=int((total == 0).sum()), query_unique_wrong=int((~tp & (total == 1)).sum()),
            any_wrong_queries=int((counts > 0).sum()), true_absent_all_rejected_queries=int((counts == 0).sum()),
            true_absent_wrong_accepted_queries=int((counts > 0).sum()),
            true_rejected_query_columns=q[~tp].tolist(), wrong_accepts_by_query=counts.tolist())
        if strategy != 'and':
            scores = a if strategy == 'eps' else b
            top = scores.argmax(0)
            true_scores = scores[truth, q]
            value['image_to_record_top1'] = int((top == truth).sum())
            value['true_tied_for_top'] = int(((scores == true_scores[None, :]).sum(0) > 1).sum())
        result[strategy] = value
    return result


def self_test():
    classes = list(range(32))
    rows = [identity(i, classes) for i in range(N)]
    assert len({r['seed'] for r in rows}) == N
    assert all(sum(q['class_label'] == c for q in queries(classes)) == 3 + (c < 4) for c in classes)
    a = np.array([[.9, .8], [.7, .1], [.2, .9]])
    b = np.array([[.9, .2], [.2, .9], [.8, .9]])
    v = evaluate(a, b, np.array([0, 2]), [0, 1, 0], [0, 0], dict(eps_cutoff=.5, z0_cutoff=.5))
    assert v['eps']['true'] == 2 and v['eps']['wrong'] == 2
    assert v['and']['true'] == 2 and v['and']['wrong'] == 0
    assert v['and']['query_unique_correct'] == v['and']['true_absent_all_rejected_queries'] == 2
    g = dict(true=np.array([[4, 3], [3, 2]]), same=np.array([[2, 0], [0, 0]]), cross=np.zeros((2, 2), int),
             eps_cutoffs=np.array([.1, .2]), z0_cutoffs=np.array([.4, .5]))
    assert choose_grid(g)['eps_cutoff'] == .1 and choose_grid(g)['development_true'] == 3
    print('SELF_TEST_PASSED', flush=True)


def run(p):
    import torch
    ids = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).splitlines()
    assert ids[1].strip() == UUID and torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    guard(start=True)
    sys.path.insert(0, str(ROOT))
    import rae_multiclass_b as core
    status('loading_existing_native_system', experiment_launched=False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rae, model, make_sampler, shape, config = core.load_system('dinov2', torch)
    assert shape == SHAPE and config == CFG
    sample = make_sampler(50)
    save(OUT / 'runtime.json', dict(torch=torch.__version__, numpy=np.__version__, gpu_uuid=UUID,
        python=sys.executable, protocol_sha256=sha(OUT/'protocol.json'), loader_sha256=sha(ROOT/'rae_multiclass_b.py'),
        historical_native_check=read(Path('E:/noiseprints-rae-results/runtime_recovery_20261120/native_check.json'))))

    def native(row, image=False):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        eps = torch.randn((1,) + SHAPE, generator=torch.Generator(device='cuda:0').manual_seed(row['seed']), device='cuda:0')
        z = sample(eps, torch.tensor([row['class_label']], device='cuda:0'))
        result = dict(eps=eps, z0=z)
        if image:
            pixels = rae.decode(z).clamp(0, 1).mul(255).to(torch.uint8)
            result.update(pixels=pixels[0].permute(1, 2, 0).cpu().numpy(), clean=rae.encode(pixels.float()/255)[0].float().cpu().numpy())
        return result

    # One known record checks restored generation before spending time on new identities.
    old_row = read(DEV/'protocol.json')['identities']['pool'][0]
    old_path = Path('E:/noiseprints-rae-data/tenk_two_route_20261120_v1/dinov2/pool') / f"class_{old_row['class_label']}_seed_{old_row['seed']}.npz"
    check = native(old_row, image=True)
    with np.load(old_path) as old:
        assert np.array_equal(check['z0'][0].cpu().numpy(), old['z0'])
        assert np.array_equal(check['clean'], old['clean']) and np.array_equal(check['pixels'], old['pixels'])
        assert ahash(check['eps'][0].cpu().numpy()) == str(old['eps_sha256'])
    save(OUT/'native_consistency.json', dict(bitwise_z0_clean_pixels_epsilon=True, historical_record=str(old_path), record_sha256=sha(old_path)))
    del check
    for i, row in enumerate(p['queries']):
        if not qpath(row).exists():
            values = native(row, image=True)
            z = values['z0'][0].cpu().numpy()
            qpath(row).parent.mkdir(parents=True, exist_ok=True)
            tmp = qpath(row).with_suffix('.part.npz')
            np.savez_compressed(tmp, z0=z, clean=values['clean'], pixels=values['pixels'],
                seed=np.array(row['seed']), class_label=np.array(row['class_label']), config_sha256=np.array(CFG),
                eps_sha256=np.array(ahash(values['eps'][0].cpu().numpy())), z0_sha256=np.array(ahash(z)),
                clean_sha256=np.array(ahash(values['clean'])))
            os.replace(tmp, qpath(row))
        load_query(row)
        status('generating_queries', completed=i+1, target=Q, candidate_completed=0, candidate_target=N, experiment_launched=True)
    # Confirm that replaying one brand-new query reproduces its stored terminal bit for bit.
    replay = native(p['queries'][0])
    assert np.array_equal(replay['z0'][0].cpu().numpy(), load_query(p['queries'][0])['z0'])
    save(OUT/'new_identity_replay_check.json', dict(query=p['queries'][0], z0_bitwise_replay=True))
    del replay
    images = torch.from_numpy(np.stack([load_query(r)['clean'].reshape(-1) for r in p['queries']])).to('cuda:0', dtype=torch.float64)
    image_norms = torch.linalg.vector_norm(images, dim=1)
    assert bool(torch.isfinite(images).all()) and bool((image_norms > 0).all())
    images = images / image_norms[:, None]
    query_map = {r['index']: r for r in p['queries']}
    chunk_dir = OUT/'chunks'
    chunk_dir.mkdir(exist_ok=True)
    started = time.monotonic()
    generated_this_run = 0
    for first in range(0, N, CHUNK):
        last = min(first+CHUNK, N)
        target = chunk_dir/f'{first:06d}_{last:06d}.npz'
        marker = target.with_suffix('.json')
        if marker.exists():
            m = read(marker)
            assert m['protocol_sha256'] == sha(OUT/'protocol.json') and m['sha256'] == sha(target)
            with np.load(target) as f:
                assert np.array_equal(f['indices'], np.arange(first,last))
                assert f['eps_scores'].shape == f['z0_scores'].shape == (last-first,Q)
                assert all(np.isfinite(f[k]).all() for k in ('eps_scores','z0_scores'))
            continue
        guard()
        scores_a, scores_b, hashes_a, hashes_b = [], [], [], []
        for index in range(first,last):
            row = identity(index,p['classes'])
            if index in query_map:
                arrays = load_query(row)
                eps = torch.randn((1,)+SHAPE,generator=torch.Generator(device='cuda:0').manual_seed(row['seed']),device='cuda:0')
                z = torch.from_numpy(arrays['z0']).to('cuda:0').unsqueeze(0)
            else:
                values = native(row)
                eps,z = values['eps'],values['z0']
            hashes_a.append(ahash(eps[0].cpu().numpy()))
            hashes_b.append(ahash(z[0].cpu().numpy()))
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            for vector, dest in ((eps,scores_a),(z,scores_b)):
                v = vector.to(dtype=torch.float64).reshape(1,-1)
                norm = torch.linalg.vector_norm(v,dim=1)
                assert bool(torch.isfinite(v).all()) and bool((norm>0).all())
                values_out = ((v/norm[:,None]) @ images.T)[0].cpu().numpy()
                assert np.isfinite(values_out).all()
                dest.append(values_out)
            generated_this_run += 1
            if (index+1)%16 == 0 or index+1==N:
                elapsed=time.monotonic()-started
                status('generating_scoring_candidates', completed=index+1, checkpointed=first, target=N,
                    query_completed=Q, experiment_launched=True, seconds_per_record=elapsed/generated_this_run,
                    eta_seconds=(N-index-1)*elapsed/generated_this_run)
        temp=target.with_suffix('.part.npz')
        np.savez(temp,indices=np.arange(first,last), eps_scores=np.stack(scores_a), z0_scores=np.stack(scores_b),
            seeds=np.array([identity(i,p['classes'])['seed'] for i in range(first,last)]),
            class_labels=np.array([identity(i,p['classes'])['class_label'] for i in range(first,last)]),
            eps_sha256=np.array(hashes_a),z0_sha256=np.array(hashes_b))
        os.replace(temp,target)
        save(marker,dict(first=first,last=last,sha256=sha(target),protocol_sha256=sha(OUT/'protocol.json')))
    # Materialize two modest 100000x100 matrices, never a 100000-square matrix.
    a,b=[np.lib.format.open_memmap(OUT/f'{key}_scores.npy',mode='w+',dtype=np.float64,shape=(N,Q)) for key in ('eps','z0')]
    for first in range(0,N,CHUNK):
        last=min(first+CHUNK,N)
        target=chunk_dir/f'{first:06d}_{last:06d}.npz'
        assert sha(target)==read(target.with_suffix('.json'))['sha256']
        with np.load(target) as f:
            a[first:last]=f['eps_scores']; b[first:last]=f['z0_scores']
    a.flush(); b.flush()
    truth=np.array([r['index'] for r in p['queries']])
    labels=np.array([identity(i,p['classes'])['class_label'] for i in range(N)])
    report=evaluate(a,b,truth,labels,[r['class_label'] for r in p['queries']],p['thresholds'])
    # Independent CPU cosine cross-checks for true and nonmatching retained query records.
    checks=[]
    for qi,ri in ((0,0),(0,1),(17,17),(51,7)):
        row=p['queries'][ri]; arrays=load_query(row)
        eps=torch.randn((1,)+SHAPE,generator=torch.Generator(device='cuda:0').manual_seed(row['seed']),device='cuda:0')[0].cpu().numpy()
        enc=load_query(p['queries'][qi])['clean'].reshape(-1).astype(np.float64)
        for key,vec,matrix in (('eps',eps,a),('z0',arrays['z0'],b)):
            x=vec.reshape(-1).astype(np.float64)
            cpu=float(np.dot(x,enc)/np.linalg.norm(x)/np.linalg.norm(enc))
            delta=abs(cpu-float(matrix[row['index'],qi]))
            assert delta<1e-10
            checks.append(dict(route=key,query_column=qi,candidate_index=row['index'],absolute_error=delta))
    result=dict(complete=True,completed=datetime.datetime.now().astimezone().isoformat(),
        protocol_sha256=sha(OUT/'protocol.json'), thresholds=p['thresholds'], results=report,
        orientation='rows=100000 candidate records; columns=100 image queries',
        true_n=Q,wrong_n=Q*(N-1),candidate_records=N,independent_query_images=Q,
        raw_query_manifest=[dict(**r,sha256=sha(qpath(r))) for r in p['queries']],cpu_checks=checks,
        score_sha256={key:sha(OUT/f'{key}_scores.npy') for key in ('eps','z0')},
        limitations=['100 queries, not 100000 queries','streamed non-query raw terminal arrays require native replay',
                     'true-absent checks remove true record from same100 queries, not independent open identities',
                     'empirical results; no cryptographic FPR or z0-provenance ZKP claimed'])
    save(OUT/'summary.json',result)
    status('complete',completed=N,target=N,queries=Q,experiment_launched=True,results=report)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('self-test','freeze','run'))
    args=parser.parse_args()
    self_test()
    if args.action=='self-test':
        return
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=='freeze':
        p=freeze(); guard(start=True)
        status('frozen_ready_not_started',thresholds=p['thresholds'],protocol_sha256=sha(OUT/'protocol.json'),experiment_launched=False)
        return
    # OS-held lock releases even on a crash; a second launcher cannot duplicate GPU work.
    import msvcrt
    lock=(OUT/'runner.lock').open('a+b');lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    try:
        p=freeze()
        if (OUT/'summary.json').exists():
            assert read(OUT/'summary.json')['complete'];print('ALREADY_COMPLETE');return
        run(p)
    except Exception:
        status('stopped_error_resume_supported',error=traceback.format_exc(),experiment_launched=False)
        raise
    finally:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1);lock.close()


if __name__=='__main__':
    main()
