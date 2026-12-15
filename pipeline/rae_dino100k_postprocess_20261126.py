"""Frozen six-condition 100-image / 100k-record postprocessing on physical GPU0.

Replay each non-query terminal once, verify historical hashes, retain raw z0 on
the new volume, and score all conditions together. No downloads or deletions.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = 'GPU-REDACTED-A'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '2'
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

BASE = Path('E:/XYR-RAE')
PARENT = BASE / 'results/dino100k_stream_20261121_v1'
OUT = BASE / 'results/dino100k_postprocess_20261126_v1'
RAW = BASE / 'data/dino100k_terminals_20261126_v1'
CORE = Path('D:/noiseprints-fuxian/analysis/rae_native')
UUID = 'GPU-REDACTED-A'
PROTOCOL_SHA = '1f8981d0cdb227d79d85224c6824cdd3212b3f17c2216df51fe9e5c59c44e3ba'
CFG = '2e34809d03620eb2982f62eb0ebca25fb95f5a14eb371b3a7f03b730cbb0374b'
SHAPE = (768, 16, 16)
N, Q, CHUNK = 100000, 100, 128
CONDITIONS = ['jpeg25', 'jpeg15', 'jpeg10', 'resize030', 'resize025', 'resize020']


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
        for b in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def ahash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def status(stage, **kw):
    value = dict(stage=stage, updated=datetime.datetime.now().astimezone().isoformat(),
                 physical_gpu=0, gpu_uuid=UUID, **kw)
    save(OUT / 'state.json', value)
    print(json.dumps(value), flush=True)


def transform(pixels, condition):
    from PIL import Image
    from torchvision import transforms
    img = Image.fromarray(pixels).convert('RGB')
    if condition.startswith('jpeg'):
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=int(condition[4:]))
        buf.seek(0)
        return np.array(Image.open(buf).convert('RGB'))
    scale = {'resize030': .30, 'resize025': .25, 'resize020': .20}[condition]
    dw, dh = max(1, int(img.width * scale)), max(1, int(img.height * scale))
    small = transforms.Resize((dh, dw))(img)
    return np.array(transforms.Resize((img.height, img.width))(small))


def evaluate(a, b, truth, labels, query_labels, rule):
    assert a.shape == b.shape == (len(labels), len(truth))
    assert np.isfinite(a).all() and np.isfinite(b).all()
    q = np.arange(len(truth))
    positive = np.zeros(a.shape, bool)
    positive[truth, q] = True
    same = np.asarray(labels)[:, None] == np.asarray(query_labels)[None, :]
    report = {}
    for name, mask in [('eps', a >= rule['eps_cutoff']), ('z0', b >= rule['z0_cutoff']),
                       ('and', (a >= rule['eps_cutoff']) & (b >= rule['z0_cutoff']))]:
        tp = mask[truth, q]
        wrong = mask & ~positive
        counts = wrong.sum(0)
        total = mask.sum(0)
        r = dict(true=int(tp.sum()), true_n=len(truth), wrong=int(counts.sum()),
                 wrong_n=int(wrong.size - len(truth)), same_wrong=int((wrong & same).sum()),
                 cross_wrong=int((wrong & ~same).sum()),
                 query_unique_correct=int((tp & (total == 1)).sum()),
                 any_wrong_queries=int((counts > 0).sum()),
                 true_absent_all_rejected_queries=int((counts == 0).sum()),
                 true_rejected_query_columns=np.flatnonzero(~tp).tolist(),
                 wrong_accepts_by_query=counts.tolist())
        if name != 'and':
            matrix = a if name == 'eps' else b
            ts = matrix[truth, q]
            r.update(image_to_record_top1=int((matrix.argmax(0) == truth).sum()),
                     true_tied_for_top=int(((matrix.max(0) == ts) & ((matrix == ts[None, :]).sum(0) > 1)).sum()))
        report[name] = r
    return report


def self_test():
    a = np.array([[.9, .2], [.2, .9], [.8, .4]])
    b = np.array([[.9, .1], [.1, .9], [.2, .8]])
    r = evaluate(a, b, np.array([0, 1]), [0, 1, 0], [0, 1], dict(eps_cutoff=.5, z0_cutoff=.5))
    assert r['eps']['true'] == r['z0']['true'] == r['and']['true'] == 2
    assert r['eps']['wrong'] == r['z0']['wrong'] == 1 and r['and']['wrong'] == 0
    assert r['and']['true_absent_all_rejected_queries'] == 2
    assert r['eps']['image_to_record_top1'] == r['z0']['image_to_record_top1'] == 2
    edge = evaluate(np.ones((2, 1)), np.array([[1.], [0.]]), np.array([0]), [0, 0], [0],
                    dict(eps_cutoff=1., z0_cutoff=1.))
    assert edge['eps']['wrong'] == 1 and edge['eps']['true_tied_for_top'] == 1
    assert edge['and']['wrong'] == 0 and edge['and']['true'] == 1


def guard(start=False):
    free = shutil.disk_usage(BASE).free
    minimum = (150 if start else 50) * 1024**3
    save(OUT / 'storage_check.json', dict(checked=datetime.datetime.now().astimezone().isoformat(),
         path=str(BASE), E_volume_free_bytes=free, minimum_bytes=minimum,
         volume_identity='eab511b7-f5ad-482e-a7fc-a4d324f31787; physical4TB WDC'))
    assert free > minimum, 'Preserve checkpoints and resume after checking storage'


def freeze():
    import PIL
    import torch
    import torchvision
    parent = read(PARENT / 'protocol.json')
    assert sha(PARENT / 'protocol.json') == PROTOCOL_SHA
    assert read(PARENT / 'summary.json')['complete']
    assert sha(CORE / 'rae_multiclass_b.py') == parent['native_loader_sha256']
    proposal = dict(version='dino100k_postprocess_20261126_v1',
        parent_protocol_sha256=PROTOCOL_SHA, source_sha256=sha(Path(__file__)),
        parent_summary_sha256=sha(PARENT / 'summary.json'),
        native_loader_sha256=parent['native_loader_sha256'],
        native_config_sha256=CFG, conditions=CONDITIONS, queries=parent['queries'],
        classes=parent['classes'], candidates=N, query_count=Q, steps=50,
        thresholds=parent['thresholds'], threshold_update=False,
        JPEG='Pillow RGB save(format=JPEG,quality=q), default subsampling/optimize/progressive; decode to RGB',
        resize='torchvision transforms.Resize default BILINEAR antialias=True, PIL RGB; int(256*scale) then back256',
        resize_sizes=[76, 64, 51], library_versions=dict(torch=torch.__version__, torchvision=torchvision.__version__, Pillow=PIL.__version__, numpy=np.__version__),
        reference='NoisePrints local src/seed_watermark/robustness_tests/config.py make_jpeg and make_resize',
        reference_sha256=sha(BASE / 'scripts/np_robustness_config_reference_20261126.py'),
        generation='native FP32+TF32, batch1; bitwise eps/z0 hash check for every candidate against parent',
        scoring='full cosine FP64 normalization and matmul, TF32 disabled; clean score cross-check <=1e-12',
        evaluation='same fixed thresholds; eps-only,z0-only,AND; image-to-record Top1 for each single route',
        denominators=dict(true_per_condition=100, wrong_per_condition=9999900),
        retention='all candidate z0 FP32 chunk arrays, all six-condition scores, transformed queries, hashes; epsilon regenerated by seed',
        storage=str(BASE), gpu_uuid=UUID, physical_gpu=0,
        limitations=['same100 queries across conditions, not600independent queries',
                     'truth-removal analysis not independent open queries', 'empirical zero not theoretical zero'])
    path = OUT / 'protocol.json'
    if path.exists():
        assert read(path) == proposal, 'Frozen postprocessing configuration changed'
    else:
        save(path, proposal)
    return parent


def run():
    import torch
    ids = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).splitlines()
    assert ids[0].strip() == UUID and torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    p = freeze()
    protocol_sha = sha(OUT / 'protocol.json')
    if (OUT / 'summary.json').exists():
        assert read(OUT / 'summary.json')['complete']
        print('ALREADY_COMPLETE', flush=True)
        return
    guard(start=True)
    sys.path.insert(0, str(CORE))
    import rae_multiclass_b as core
    status('loading_existing_native_system', candidate_completed=0, target=N)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rae, model, make_sampler, shape, config = core.load_system('dinov2', torch)
    assert shape == SHAPE and config == CFG
    sample = make_sampler(50)

    def native(row):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        e = torch.randn((1,) + SHAPE, generator=torch.Generator(device='cuda:0').manual_seed(row['seed']), device='cuda:0')
        z = sample(e, torch.tensor([row['class_label']], device='cuda:0'))
        return e, z

    def identity(index):
        j, ci = divmod(index, 32)
        return dict(index=index, seed=80000000 + ci * 100000 + j, class_label=p['classes'][ci])

    # Confirm native replay before preparing all conditions or starting the long loop.
    check_row = p['queries'][0]
    e, z = native(check_row)
    with np.load(PARENT / 'queries' / f"query_{check_row['index']:06d}.npz") as f:
        assert ahash(e[0].cpu().numpy()) == str(f['eps_sha256'])
        assert np.array_equal(z[0].cpu().numpy(), f['z0'])
        pixels = rae.decode(z).clamp(0, 1).mul(255).to(torch.uint8)
        assert np.array_equal(pixels[0].permute(1, 2, 0).cpu().numpy(), f['pixels'])
        assert np.array_equal(rae.encode(pixels.float() / 255)[0].float().cpu().numpy(), f['clean'])
    save(OUT / 'native_replay_check.json', dict(record=check_row, epsilon_z0_pixels_clean_bitwise=True, physical_gpu=0))
    del e, z, pixels
    all_enc = [[] for _ in range(7)]
    query_paths = []
    for qi, row in enumerate(p['queries']):
        source = PARENT / 'queries' / f"query_{row['index']:06d}.npz"
        target = OUT / 'queries' / source.name
        with np.load(source) as original:
            original_clean = original['clean'].copy()
            original_pixels = original['pixels'].copy()
        if not target.exists():
            transformed = np.stack([transform(original_pixels, c) for c in CONDITIONS])
            enc = []
            for arr in transformed:
                t = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0).to('cuda:0', dtype=torch.float32) / 255
                enc.append(rae.encode(t)[0].float().cpu().numpy())
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix('.part.npz')
            np.savez_compressed(tmp, transformed_pixels=transformed, encoded=np.stack(enc),
                                parent_query_sha256=np.array(sha(source)), protocol_sha256=np.array(protocol_sha))
            os.replace(tmp, target)
        with np.load(target) as f:
            assert str(f['parent_query_sha256']) == sha(source) and str(f['protocol_sha256']) == protocol_sha
            enc = f['encoded']
            assert enc.shape == (6,) + SHAPE and enc.dtype == np.float32 and np.isfinite(enc).all()
            all_enc[0].append(original_clean.reshape(-1))
            for ci in range(6):
                all_enc[ci + 1].append(enc[ci].reshape(-1).copy())
        query_paths.append(dict(index=row['index'], sha256=sha(target)))
        status('encoding_postprocessed_queries', completed=qi + 1, target=Q, candidate_target=N)
    # 700 query representations share one matrix multiplication per route.
    enc_cpu = np.stack([v for block in all_enc for v in block])
    images = torch.from_numpy(enc_cpu).to('cuda:0', dtype=torch.float64)
    norms = torch.linalg.vector_norm(images, dim=1)
    assert bool(torch.isfinite(images).all()) and bool((norms > 0).all())
    images = (images / norms[:, None]).T.contiguous()
    del all_enc, enc_cpu
    qmap = {r['index']: r for r in p['queries']}
    started = time.monotonic()
    processed = 0
    max_clean_delta = 0.
    for first in range(0, N, CHUNK):
        last = min(first + CHUNK, N)
        tag = f'{first:06d}_{last:06d}'
        target = OUT / 'chunks' / (tag + '.npz')
        marker = target.with_suffix('.json')
        raw = RAW / (tag + '.npy')
        if marker.exists():
            m = read(marker)
            assert m['protocol_sha256'] == protocol_sha and sha(target) == m['scores_sha256']
            assert sha(raw) == m['z0_raw_sha256']
            max_clean_delta = max(max_clean_delta, m['max_clean_score_absolute_error'])
            continue
        guard()
        with np.load(PARENT / 'chunks' / (tag + '.npz')) as f:
            historical = {k: f[k].copy() for k in ('eps_sha256', 'z0_sha256', 'eps_scores', 'z0_scores')}
        scores_a, scores_b, raw_rows = [], [], []
        for index in range(first, last):
            row = identity(index)
            if index in qmap:
                e = torch.randn((1,) + SHAPE, generator=torch.Generator(device='cuda:0').manual_seed(row['seed']), device='cuda:0')
                with np.load(PARENT / 'queries' / f'query_{index:06d}.npz') as f:
                    z_np = f['z0'].copy()
                z = torch.from_numpy(z_np).unsqueeze(0).to('cuda:0')
            else:
                e, z = native(row)
                z_np = z[0].cpu().numpy()
            off = index - first
            assert ahash(e[0].cpu().numpy()) == str(historical['eps_sha256'][off]), f'epsilon replay mismatch{index}'
            assert ahash(z_np) == str(historical['z0_sha256'][off]), f'z0 replay mismatch{index}'
            raw_rows.append(z_np.copy())
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            for key, vector, dest in [('eps', e, scores_a), ('z0', z, scores_b)]:
                u = vector.reshape(1, -1).to(dtype=torch.float64)
                norm = torch.linalg.vector_norm(u, dim=1)
                assert bool(torch.isfinite(u).all()) and bool((norm > 0).all())
                result = ((u / norm[:, None]) @ images)[0].cpu().numpy().reshape(7, Q)
                delta = float(np.max(np.abs(result[0] - historical[key + '_scores'][off])))
                assert delta < 1e-12, f'clean score mismatch{index}:{key}:{delta}'
                max_clean_delta = max(max_clean_delta, delta)
                dest.append(result[1:].copy())
            processed += 1
            if (index + 1) % 16 == 0 or index + 1 == N:
                elapsed = time.monotonic() - started
                status('replaying_candidates_and_scoring_six_conditions', completed=index + 1,
                       checkpointed=first, target=N, conditions=CONDITIONS,
                       seconds_per_record=elapsed / processed, eta_seconds=(N - index - 1) * elapsed / processed)
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw_tmp = raw.with_suffix('.part.npy')
        np.save(raw_tmp, np.stack(raw_rows), allow_pickle=False)
        os.replace(raw_tmp, raw)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix('.part.npz')
        np.savez(tmp, indices=np.arange(first, last), eps_scores=np.stack(scores_a), z0_scores=np.stack(scores_b),
                 seeds=np.array([identity(i)['seed'] for i in range(first, last)]),
                 class_labels=np.array([identity(i)['class_label'] for i in range(first, last)]))
        os.replace(tmp, target)
        save(marker, dict(first=first, last=last, scores_sha256=sha(target), z0_raw_sha256=sha(raw),
                          protocol_sha256=protocol_sha, all_native_hashes_matched=True,
                          max_clean_score_absolute_error=max_clean_delta))
        status('checkpoint_committed', completed=last, checkpointed=last, target=N,
               retained_z0_records=last, conditions=CONDITIONS,
               seconds_per_record=(time.monotonic()-started)/processed)
    del images, rae, model, sample
    torch.cuda.empty_cache()
    truth = np.array([r['index'] for r in p['queries']])
    labels = np.array([identity(i)['class_label'] for i in range(N)])
    query_labels = [r['class_label'] for r in p['queries']]
    reports = {}
    for ci, condition in enumerate(CONDITIONS):
        status('assembling_and_evaluating', condition=condition, completed=N, target=N)
        guard()
        folder = OUT / condition
        folder.mkdir(exist_ok=True)
        a, b = [np.lib.format.open_memmap(folder / f'{k}_scores.npy', mode='w+', dtype=np.float64, shape=(N, Q)) for k in ('eps', 'z0')]
        for first in range(0, N, CHUNK):
            last = min(first + CHUNK, N)
            target = OUT / 'chunks' / f'{first:06d}_{last:06d}.npz'
            assert sha(target) == read(target.with_suffix('.json'))['scores_sha256']
            with np.load(target) as f:
                a[first:last] = f['eps_scores'][:, ci, :]
                b[first:last] = f['z0_scores'][:, ci, :]
        a.flush(); b.flush()
        report = dict(condition=condition, thresholds=p['thresholds'],
                      results=evaluate(a, b, truth, labels, query_labels, p['thresholds']),
                      score_sha256={k: sha(folder / f'{k}_scores.npy') for k in ('eps', 'z0')})
        save(folder / 'summary.json', report)
        reports[condition] = report
        del a, b
    summary = dict(complete=True, completed=datetime.datetime.now().astimezone().isoformat(),
                   protocol_sha256=protocol_sha, parent_protocol_sha256=PROTOCOL_SHA,
                   conditions=reports, raw_query_manifest=query_paths,
                   retained_terminal_records=N, terminal_root=str(RAW),
                   all_candidate_replay_hashes_matched=True, max_clean_score_absolute_error=max_clean_delta,
                   candidate_records=N, independent_query_images=Q,
                   thresholds_frozen_unchanged=True,
                   limitations=read(OUT / 'protocol.json')['limitations'])
    save(OUT / 'summary.json', summary)
    status('complete', completed=N, target=N, conditions_complete=6, terminal_records=N)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['self-test', 'run'])
    args = ap.parse_args()
    self_test()
    if args.action == 'self-test':
        print('SELF_TEST_OK', flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    import msvcrt
    lock = (OUT / 'runner.lock').open('a+b')
    lock.seek(0); lock.write(b'0'); lock.flush(); lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    try:
        run()
    except Exception:
        status('stopped_error_resume_supported', error=traceback.format_exc())
        raise
    finally:
        lock.seek(0); msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1); lock.close()


if __name__ == '__main__':
    main()
