"""Fixed, independent multiclass confirmation using each system's native pipeline."""
import argparse
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import numpy as np

ROOT = Path(r'D:\noiseprints-fuxian\analysis\rae_native')
CLASSES = [0, 142, 285, 428, 570, 713, 856, 999]


def save_json(path, value):
    tmp = path.with_suffix('.part.json')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def summary(matrix, labels, draws=5000):
    n = len(matrix)
    ids = np.arange(n)
    assert matrix.shape == (n, n) and n > 1 and np.isfinite(matrix).all()
    diag = matrix.diagonal()
    mask = ~np.eye(n, dtype=bool)
    wrong = np.where(mask, matrix, -np.inf)
    delta = diag - (matrix.sum(1) - diag) / (n - 1)
    rng = np.random.default_rng(20261109)
    groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    # Condition on the eight fixed classes; these are not population-level class CIs.
    boot = sum(delta[rng.choice(g, (draws, len(g)))].sum(1) for g in groups) / n
    null_global = np.array([matrix[ids, rng.permutation(n)].mean() for _ in range(draws)])
    null_class = np.empty(draws)
    for k in range(draws):
        perm = ids.copy()
        for g in groups:
            perm[g] = rng.permutation(g)
        null_class[k] = matrix[ids, perm].mean()
    fwd, rev = matrix.argmax(1), matrix.argmax(0)
    return dict(n=n, matched_mean=float(diag.mean()), off_mean=float(matrix[mask].mean()),
                off_sd=float(matrix[mask].std(ddof=1)), excess=float(delta.mean()),
                excess_ci95=np.quantile(boot, [.025, .975]).tolist(),
                permutation_p_global=float((1 + (null_global >= diag.mean()).sum()) / (draws + 1)),
                permutation_p_within_class=float((1 + (null_class >= diag.mean()).sum()) / (draws + 1)),
                noise_to_image_correct=int((fwd == ids).sum()),
                image_to_noise_correct=int((rev == ids).sum()),
                noise_to_image_min_margin=float((diag - wrong.max(1)).min()),
                image_to_noise_min_margin=float((diag - wrong.max(0)).min()),
                wrong_noise_indices=ids[fwd != ids].tolist(), wrong_image_indices=ids[rev != ids].tolist(),
                max_noises_to_one_image=int(np.bincount(fwd, minlength=n).max()),
                max_images_to_one_noise=int(np.bincount(rev, minlength=n).max()), paired_scores=diag.tolist())


def matrices(a, b):
    a, b = [np.asarray(v, dtype=np.float64).reshape(len(v), -1) for v in (a, b)]
    an, bn = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    assert np.all(an > 0) and np.all(bn > 0)
    dot = a @ b.T
    return dict(cosine=dot / an[:, None] / bn[None, :],
                negative_l2_squared=-(an[:, None] ** 2 + bn[None, :] ** 2 - 2 * dot))


def analyze(out, count, steps):
    rows, identities = [], []
    for ci, label in enumerate(CLASSES):
        for j in range(count):
            seed = 200000 + ci * 1000 + j
            with np.load(out / f'class_{label}_seed_{seed}_steps_{steps}.npz') as f:
                rows.append({k: f[k].reshape(-1).copy() for k in ('eps', 'z0', 'enc')})
            identities.append(dict(class_label=label, seed=seed))
    labels = np.array([r['class_label'] for r in identities])
    a = np.stack([r['eps'] for r in rows])
    result = dict(identities=identities, steps=steps, directions='rows=noise; columns=readout',
                  ci_scope='conditional on fixed classes; stratified sample bootstrap', readouts={})
    for key in ('z0', 'enc'):
        b = np.stack([r[key] for r in rows])
        result['readouts'][key] = {}
        for metric, matrix in matrices(a, b).items():
            report = dict(mixed=summary(matrix, labels), same_class={}, nested_balanced={})
            for label in CLASSES:
                idx = np.flatnonzero(labels == label)
                report['same_class'][str(label)] = summary(matrix[np.ix_(idx, idx)], labels[idx])
            queries = np.concatenate([np.flatnonzero(labels == c)[:4] for c in CLASSES])
            for per_class in (8, 16, 32, 64):
                if per_class > count:
                    continue
                idx = np.concatenate([np.flatnonzero(labels == c)[:per_class] for c in CLASSES])
                local = np.searchsorted(idx, queries)
                sub = matrix[np.ix_(idx, idx)]
                report['nested_balanced'][str(len(idx))] = dict(
                    all_queries=summary(sub, labels[idx]), fixed_queries_n=len(queries),
                    fixed_noise_to_image_correct=int((sub[local].argmax(1) == local).sum()),
                    fixed_image_to_noise_correct=int((sub[:, local].argmax(0) == local).sum()))
            result['readouts'][key][metric] = report
        save_json(out / 'analysis.json', result)
        print('ANALYZED', key, flush=True)
    return result


def load_system(system, torch):
    if system == 'siglip2':
        sys.path.insert(0, r'D:\models\siglip2-rae')
        import siglip_native_probe_b as native
        from omegaconf import OmegaConf
        os.chdir(native.REPO)
        cfg_path = Path('configs/stage2/sampling/imagenet/ddt-en28d1152hd72-dn2d2048hd128-rae-siglip2-vit-b-vpred-t4c8.yaml')
        cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(native.Stage2Config), OmegaConf.load(cfg_path)))
        cfg.post_process()
        cfg.stage_1.params['pretrained_decoder_path'] = str(native.SYSTEM / 'decoder.pt')
        cfg.stage_1.params['normalization_stat_path'] = str(native.SYSTEM / 'stats.pt')
        cfg.stage_2.ckpt = str(native.SYSTEM / 'stage2_ema.pt')
        cfg.prepare_model_params()
        rae = native.instantiate_from_config(cfg.stage_1).cuda().eval()
        model = native.instantiate_from_config(cfg.stage_2).cuda().eval()
        assert not cfg.guidance.any_guidance_active
        fn, kwargs = native.get_model_forward_fn(model, cfg.guidance)
        shift = math.sqrt(cfg.misc.time_dist_shift_dim / cfg.misc.time_dist_shift_base)
        transport = native.create_transport(cfg.transport, time_dist_shift=shift, time_dist_shift_eval=shift)
        def sampler(steps):
            cfg.sampler.num_steps = steps
            sample = native.create_sampler(transport, cfg.guidance).sample_ode(**dataclasses.asdict(cfg.sampler))
            return lambda eps, label: sample(eps, fn, context=label, attn_mask=None, **kwargs)[-1]
        decoder_path = native.SYSTEM / 'decoder.pt'
        shape = tuple(cfg.misc.latent_size)
    else:
        sys.path.insert(0, str(ROOT))
        import probe as native
        os.chdir(native.REPO)
        cfg_path = Path('configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml')
        rae_cfg, model_cfg, transport_cfg, sampler_cfg, guidance_cfg, misc, _, _ = native.parse_configs(str(cfg_path))
        encoder = str(native.REPO / 'hf_encoder')
        rae_cfg.params.encoder_config_path = encoder
        rae_cfg.params.encoder_params.dinov2_path = encoder
        rae = native.instantiate_from_config(rae_cfg).cuda().eval()
        model = native.instantiate_from_config(model_cfg).cuda().eval()
        assert guidance_cfg.scale == 1.0 and sampler_cfg.mode == 'ODE'
        shift = math.sqrt(misc.time_dist_shift_dim / misc.time_dist_shift_base)
        transport = native.create_transport(**transport_cfg.params, time_dist_shift=shift)
        def sampler(steps):
            sample = native.Sampler(transport).sample_ode(sampling_method=sampler_cfg.params.sampling_method,
                num_steps=steps, atol=sampler_cfg.params.atol, rtol=sampler_cfg.params.rtol,
                reverse=sampler_cfg.params.reverse)
            return lambda eps, label: sample(eps, model.forward, y=label)[-1]
        decoder_path = Path(rae_cfg.params.pretrained_decoder_path)
        shape = tuple(misc.latent_size)
    state = torch.load(decoder_path, map_location='cpu', weights_only=False)
    assert set(state) == set(rae.decoder.state_dict()), 'decoder keys mismatch'
    assert all(state[k].shape == v.shape for k, v in rae.decoder.state_dict().items())
    del state
    assert shape == (768, 16, 16)
    return rae, model, sampler, shape, hashlib.sha256(cfg_path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--system', choices=['dinov2', 'siglip2'], required=True)
    ap.add_argument('--count', type=int, default=64)
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--analyze-only', action='store_true')
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    if args.self_test:
        eye = np.eye(8)
        for matrix in matrices(eye, eye).values():
            assert summary(matrix, np.zeros(8), 100)['noise_to_image_correct'] == 8
        assert summary(matrices(eye, np.roll(eye, 1, 0))['cosine'], np.zeros(8), 100)['image_to_noise_correct'] == 0
        print('SELF_TEST_OK')
        return
    assert args.count in (32, 64)
    out = ROOT / 'multiclass_v1' / args.system / f'steps{args.steps}_n{args.count * len(CLASSES)}'
    out.mkdir(parents=True, exist_ok=True)
    protocol = dict(system=args.system, classes=CLASSES, per_class=args.count, steps=args.steps,
        seed_rule='200000 + class_index * 1000 + sample_index', precision='FP32+TF32', cfg=1,
        quantization='native clamp * 255 -> uint8 truncation; old DINO probes used rounding',
        independent_of_previous_samples=True, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if (out / 'protocol.json').exists():
        assert json.loads((out / 'protocol.json').read_text(encoding='utf-8')) == protocol
    else:
        save_json(out / 'protocol.json', protocol)
    if not args.analyze_only:
        import torch
        from PIL import Image
        torch.set_num_threads(4)
        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print('LOADING', args.system, flush=True)
        rae, model, make_sampler, shape, config_hash = load_system(args.system, torch)
        sample = make_sampler(args.steps)
        save_json(out / 'runtime.json', dict(torch=torch.__version__, numpy=np.__version__,
            gpu=torch.cuda.get_device_name(0), source_config_sha256=config_hash))
        for ci, label in enumerate(CLASSES):
            condition = torch.tensor([label], device='cuda:0')
            for j in range(args.count):
                seed = 200000 + ci * 1000 + j
                path = out / f'class_{label}_seed_{seed}_steps_{args.steps}.npz'
                tic = time.monotonic()
                if not path.exists():
                    generator = torch.Generator(device='cuda:0').manual_seed(seed)
                    eps = torch.randn((1,) + shape, generator=generator, device='cuda:0')
                    z0 = sample(eps, condition)
                    image = rae.decode(z0).clamp(0, 1)
                    pixels = image.mul(255).to(torch.uint8)
                    enc = rae.encode(pixels.float() / 255)
                    arrays = {k: v[0].float().cpu().numpy() for k, v in [('eps', eps), ('z0', z0), ('enc', enc)]}
                    if args.system == 'dinov2':
                        rounded = rae.encode(image.mul(255).round() / 255)
                        arrays['enc_rounded_legacy'] = rounded[0].float().cpu().numpy()
                    assert all(v.shape == shape and np.isfinite(v).all() for v in arrays.values())
                    tmp = path.with_suffix('.part.npz')
                    np.savez_compressed(tmp, **arrays)
                    os.replace(tmp, path)
                    if j < 2:
                        Image.fromarray(pixels[0].permute(1, 2, 0).cpu().numpy()).save(path.with_suffix('.png'))
                save_json(out / 'progress.json', dict(completed=ci * args.count + j + 1,
                    target=len(CLASSES) * args.count, class_label=label, last_seed=seed))
                print(f'SAMPLE {ci * args.count + j + 1}/{len(CLASSES) * args.count} class={label} seed={seed} seconds={time.monotonic()-tic:.2f}', flush=True)
        del rae, model, sample
        torch.cuda.empty_cache()
    analyze(out, args.count, args.steps)
    print('MULTICLASS_DONE', args.system, flush=True)


if __name__ == '__main__':
    main()
