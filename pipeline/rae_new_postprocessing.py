"""Score new transforms on existing queries and candidates, with frozen rules."""

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


ROOT = Path("E:/XYR-RAE")
OUT = ROOT / "results/rae_postprocessing_extension_20261211"
SYSTEMS = ("dinov2_ag256", "siglip2", "pe", "dinov2_native256", "dinov2_512")
CONDITIONS = (
    "clean", "crop95", "crop90", "shift", "blur2", "blur4", "noise01", "noise02",
    "brightness2", "brightness3", "contrast2", "contrast3",
)
N, Q, CHUNK = 100000, 100, 128


def transform(pixels, condition, column):
    if condition == "clean":
        return pixels
    image = Image.fromarray(pixels)
    w, h = image.size
    if condition.startswith("crop"):
        ratio = int(condition[4:]) / 100
        cw, ch = round(w * ratio), round(h * ratio)
        x, y = (w - cw) // 2, (h - ch) // 2
        image = image.crop((x, y, x + cw, y + ch)).resize((w, h), Image.Resampling.BILINEAR)
    elif condition == "shift":
        delta = 2 if w == 256 else 4
        return np.pad(pixels, ((delta, 0), (delta, 0), (0, 0)), mode="reflect")[:h, :w]
    elif condition.startswith("blur"):
        image = image.filter(ImageFilter.GaussianBlur(int(condition[4:])))
    elif condition.startswith("noise"):
        sigma = int(condition[5:]) / 10
        noise = np.random.default_rng(20261211 + column).standard_normal(pixels.shape)
        return np.rint(np.clip(pixels / 255.0 + sigma * noise, 0, 1) * 255).astype(np.uint8)
    elif condition.startswith("brightness"):
        image = ImageEnhance.Brightness(image).enhance(int(condition[-1]))
    elif condition.startswith("contrast"):
        image = ImageEnhance.Contrast(image).enhance(int(condition[-1]))
    else:
        raise ValueError(condition)
    return np.asarray(image)


def tally(mask, truth):
    true = mask[truth, np.arange(Q)]
    wrong = mask.sum(axis=0) - true
    return [int(true.sum()), int(wrong.sum()), int((wrong > 0).sum())]


def summarize(e, z, truth, rules):
    noise = e >= rules["eps_dev0"]["eps"]
    terminal = z >= rules["z_dev0"]["z0"]
    relaxed = e >= rules["and_dev0"]["eps"]
    gate = z >= rules["and_dev0"]["z0"]
    joint = relaxed & gate
    entered = relaxed & ~noise
    masks = {
        "noise": noise, "terminal": terminal, "and": joint,
        "gained": joint & ~noise, "lost": noise & ~joint,
        "entered": entered, "filtered": entered & ~gate,
        "only_eps_failed": ~relaxed & gate,
        "only_z0_failed": relaxed & ~gate,
        "both_failed": ~relaxed & ~gate,
    }
    counts = {key: tally(mask, truth) for key, mask in masks.items()}
    assert counts["and"][0] == counts["noise"][0] + counts["gained"][0] - counts["lost"][0]
    return dict(counts=counts, true_scores=np.column_stack(
        (e[truth, np.arange(Q)], z[truth, np.arange(Q)])
    ).tolist())


def run(system):
    sys.path.insert(0, str(ROOT / "scripts"))
    import five_suite_100k_20261130 as old

    basic = system == "dinov2_native256"
    parent = ROOT / "results/dino100k_stream_20261121_v1" if basic else old.ROOT / system
    data = old.DATA / system
    raw = ROOT / "data/dino100k_terminals_20261126_v1" if basic else data / "test_terminals"
    source_queries = parent / "queries" if basic else data / "queries"
    run_dir = OUT / system
    marker = run_dir / "summary.json"
    if marker.is_file() and old.read(marker)["complete"]:
        return
    p = old.read(parent / "protocol.json")
    summary = old.read(parent / "summary.json")
    assert summary["complete"] and old.sha(parent / "protocol.json") == summary["protocol_sha256"]
    rule_record = next(r for r in old.read(Path(__file__).with_name("rae_threshold_ablation.json"))
                       if r["system"] == system)
    rules = {key: rule_record["rules"][key] for key in ("eps_dev0", "z_dev0", "and_dev0")}
    official = p["thresholds"] if basic else summary["thresholds"]
    assert rules["and_dev0"]["eps"] == official["eps_cutoff"]
    assert rules["and_dev0"]["z0"] == official["z0_cutoff"]
    shape = tuple(p["shape"])
    queries = p["queries"]
    truth = np.array([row["index"] for row in queries])
    assert len(truth) == len(set(truth)) == Q
    original_chunks = parent / "test_chunks"
    chunk_tags = [(i, min(i + CHUNK, N)) for i in range(0, N, CHUNK)]
    assert all((raw / f"{i:06d}_{j:06d}.npy").is_file() for i, j in chunk_tags)
    manifest = dict(system=system, conditions=list(CONDITIONS), rules=rules, queries=queries,
                    parent_protocol_sha256=summary["protocol_sha256"], script_sha256=old.sha(Path(__file__)),
                    transform="center crop/resize bilinear; diagonal reflect shift 2px/256 or 4px/512; PIL blur radii 2/4 in pixels; paired Gaussian noise sigma 0.1/0.2; PIL brightness/contrast factors 2/3",
                    candidates=N, query_count=Q, gpu=1)
    protocol = run_dir / "protocol.json"
    if protocol.exists():
        assert old.read(protocol) == manifest
    else:
        old.save(protocol, manifest)

    def progress(stage, **details):
        record = dict(system=system, stage=stage, **details)
        old.save(run_dir / "state.json", record)
        print(json.dumps(record), flush=True)

    torch = old.device(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cache = run_dir / "encoded_queries.npy"
    if not cache.exists():
        progress("loading_existing_encoder")
        if basic:
            sys.path.insert(0, "D:/noiseprints-fuxian/analysis/rae_native")
            from rae_multiclass_b import load_system
            rae, model, sampler, loaded_shape, _ = load_system("dinov2", torch)
            assert tuple(loaded_shape) == shape
            del model, sampler
        else:
            rae, sample, _ = old.load_native(system, torch)
            del sample
        gc.collect()
        torch.cuda.empty_cache()
        tmp = cache.with_suffix(".part.npy")
        encoded = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32,
                                             shape=(len(CONDITIONS), Q, *shape))
        for col, row in enumerate(queries):
            name = f"{row['index']:06d}.npz"
            source = source_queries / (f"query_{name}" if basic else name)
            with np.load(source, allow_pickle=False) as original:
                pixels, clean = original["pixels"], original["clean"]
                assert pixels.dtype == np.uint8 and clean.shape == shape
                assert old.ahash(clean) == str(original["clean_sha256"])
            encoded[0, col] = clean
            for ci, condition in enumerate(CONDITIONS[1:], 1):
                image = transform(pixels, condition, col)
                inp = torch.from_numpy(image.copy()).permute(2, 0, 1)[None].to("cuda", dtype=torch.float32)
                encoded[ci, col] = rae.encode(inp / 255)[0].float().cpu().numpy()
            if (col + 1) % 20 == 0:
                progress("encoding_queries", queries=col + 1)
        encoded.flush()
        del encoded, rae
        gc.collect()
        torch.cuda.empty_cache()
        os.replace(tmp, cache)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    enc = np.load(cache, mmap_mode="r", allow_pickle=False)
    dim = int(np.prod(shape))
    hs = torch.empty((dim, len(CONDITIONS) * Q), dtype=torch.float64, device="cuda")
    for ci in range(len(CONDITIONS)):
        h = torch.from_numpy(enc[ci].reshape(Q, dim).copy()).to("cuda", dtype=torch.float64)
        hs[:, ci * Q:(ci + 1) * Q] = torch.nn.functional.normalize(h, dim=1).T
    del h
    clean_folder = parent if basic else parent / "clean"
    check = {k: np.load(clean_folder / f"{k}_scores.npy", mmap_mode="r", allow_pickle=False)
             for k in ("eps", "z0")}
    chunk_folder = run_dir / "chunks"
    chunk_folder.mkdir(exist_ok=True)
    generator = torch.Generator(device="cuda:0")
    start = time.monotonic()
    for first, last in chunk_tags:
        tag = f"{first:06d}_{last:06d}"
        result = chunk_folder / f"{tag}.npz"
        if result.exists():
            continue
        if basic:
            seeds = [80000000 + (i % 32) * 100000 + i // 32 for i in range(first, last)]
        else:
            seeds = [old.identity(system, "test", i, p["classes"])["seed"] for i in range(first, last)]
        eps = torch.stack([torch.randn(dim, generator=generator.manual_seed(seed), device="cuda")
                           for seed in seeds])
        raw_chunk = raw / f"{tag}.npy"
        if not basic:
            assert old.sha(raw_chunk) == old.read(original_chunks / f"{tag}.json")["z0_sha256"]
        z = np.load(raw_chunk, allow_pickle=False)
        assert z.dtype == np.float32 and z.shape == (last - first, *shape)
        scores = {}
        for key, vec in (("eps", eps), ("z0", torch.from_numpy(z.reshape(last - first, dim)))):
            unit = torch.nn.functional.normalize(vec.to(device="cuda", dtype=torch.float64), dim=1)
            values = (unit @ hs).cpu().numpy().reshape(last - first, len(CONDITIONS), Q)
            assert np.isfinite(values).all()
            error = float(np.max(np.abs(values[:, 0] - check[key][first:last])))
            assert error < 1e-10, (system, key, first, error)
            scores[key] = values
        temp = result.with_suffix(".part.npz")
        np.savez(temp, **scores)
        os.replace(temp, result)
        if first == 0 or last % (CHUNK * 32) == 0 or last == N:
            progress("scoring_existing_candidates", candidates=last, elapsed_seconds=round(time.monotonic()-start))
    del hs, eps, unit
    torch.cuda.empty_cache()
    progress("summarizing")
    reports = {}
    for ci, condition in enumerate(CONDITIONS):
        destination = run_dir / condition
        destination.mkdir(exist_ok=True)
        arrays = {key: np.lib.format.open_memmap(destination / f"{key}_scores.npy", mode="w+",
                                                dtype=np.float64, shape=(N, Q))
                  for key in ("eps", "z0")}
        for first, last in chunk_tags:
            with np.load(chunk_folder / f"{first:06d}_{last:06d}.npz", allow_pickle=False) as scores:
                for key in arrays:
                    arrays[key][first:last] = scores[key][:, ci]
        for array in arrays.values():
            array.flush()
        report = summarize(arrays["eps"], arrays["z0"], truth, rules)
        if condition == "clean":
            for key, source in (("noise", "eps_dev0"), ("terminal", "z_dev0"), ("and", "and_dev0")):
                assert report["counts"][key] == rule_record["results"]["clean"][source]
        reports[condition] = report
        del arrays, array
        old.save(run_dir / "partial_summary.json", dict(complete=False, results=reports))
    old.save(marker, dict(complete=True, **manifest, results=reports))
    progress("complete")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=SYSTEMS)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        image = np.arange(256 * 256 * 3, dtype=np.uint8).reshape(256, 256, 3)
        for condition in CONDITIONS:
            output = transform(image, condition, 0)
            assert output.shape == image.shape and output.dtype == np.uint8
            assert np.array_equal(output, transform(image, condition, 0))
        assert tally(np.eye(Q, dtype=bool), np.arange(Q)) == [100, 0, 0]
    elif args.system:
        run(args.system)
    else:
        failures = []
        for system in SYSTEMS:
            code = subprocess.call([sys.executable, "-u", __file__, "--system", system])
            if code:
                failures.append(system)
                print(json.dumps(dict(system=system, stage="error", exit_code=code)), flush=True)
        raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
