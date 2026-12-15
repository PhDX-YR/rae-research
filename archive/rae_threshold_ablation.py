"""CPU replay of saved RAE scores. Stdout is JSONL; --output saves combined JSON."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

N = 10240
DEV_WRONG = N * (N - 1)
TEST_WRONG = 9999900
ALPHAS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-10, 1e-12, 1e-15, 2.0**-64, 1e-25, 2.0**-128)
CONDITIONS = "clean jpeg25 jpeg15 jpeg10 resize030 resize025 resize020".split()
SYSTEMS = "dinov2_native256 dinov2_ag256 siglip2 pe dinov2_512".split()
BUDGETS = (0, 10, DEV_WRONG // 1000)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def scores(path, digest, shape):
    assert sha(path) == digest, path
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    assert a.shape == shape and a.dtype == np.float64, (path, a.shape, a.dtype)
    print(f"{path}: shape={a.shape}, dtype={a.dtype}", file=sys.stderr, flush=True)
    return a


def update_top(top, values, k):
    if len(values) > k:
        values = np.partition(values, len(values)-k)[-k:]
    values = np.r_[top, values]
    return np.partition(values, len(values)-k)[-k:] if len(values)>k else values


def choose(top, budget):
    if len(top) <= budget:
        return -1.0
    return float(np.nextafter(np.sort(top)[-(budget+1)], np.inf))


def dev_calibration(pairs, cuts):
    z_all=np.empty(DEV_WRONG, dtype=np.float64)
    cursor=0
    etop=np.empty(0); ztop=np.empty(0)
    hybrid={k:-np.inf for k in tuple(cuts)}
    et=[]; zt=[]
    for first, a, b in pairs:
        for lo in range(0,len(a),128):
            hi=min(lo+128,len(a))
            e,z=np.asarray(a[lo:hi,:N]),np.asarray(b[lo:hi,:N])
            assert np.isfinite(e).all() and np.isfinite(z).all()
            r=np.arange(hi-lo); c=first+lo+r
            et.extend(e[r,c]); zt.extend(z[r,c])
            wrong=np.ones(e.shape,dtype=bool); wrong[r,c]=False
            x,y=e[wrong],z[wrong]
            z_all[cursor:cursor+len(y)]=y; cursor+=len(y)
            etop=update_top(etop,x,1)
            ztop=update_top(ztop,y,BUDGETS[-1]+1)
            for k in hybrid:
                valid=y[x>=cuts[k]]
                if len(valid): hybrid[k]=max(hybrid[k],float(valid.max()))
    assert cursor==DEV_WRONG and len(et)==len(zt)==N
    e,z=np.asarray(et),np.asarray(zt)
    def work(a,b):
        return dict(eps=a,z0=b,dev_true=int(((e>=a)&(z>=b)).sum()))
    rules={"eps_dev0":work(choose(etop,0),-1.0)}
    for n in BUDGETS:
        tau=choose(ztop,n)
        rules[f"z_dev{n}"]=dict(work(-1.0,tau),dev_wrong=int((ztop>=tau).sum()))
    for k,v in hybrid.items():
        rules["hybrid_"+k]=work(cuts[k],float(np.nextafter(v,np.inf)) if np.isfinite(v) else -1.)
    stats=dict(mean=float(z_all.mean()),std=float(z_all.std()),max=float(z_all.max()),
               q99=float(np.quantile(z_all,.99,overwrite_input=True)))
    return rules,stats


def tally(mask, ix):
    q=np.arange(len(ix))
    t=mask[ix,q].copy()
    w=mask.sum(axis=0)-t
    return [int(t.sum()),int(w.sum()),int((w>0).sum())]


def run(root, basic_dev, basic_grid):
    for name in SYSTEMS:
        basic=name==SYSTEMS[0]
        f=root/"dino100k_stream_20261121_v1" if basic else root/"five_suite100k_20261130_v1"/name
        p=read(f/"protocol.json"); s=read(f/"summary.json")
        assert s["complete"] and sha(f/"protocol.json")==s["protocol_sha256"]
        official=p["thresholds"] if basic else s["thresholds"]
        d=math.prod(p["shape"])
        q=t.isf(ALPHAS,d-1)
        theory=(q/np.sqrt(d-1+q*q)).tolist()
        cuts=dict(zip((f"1e-{i}" for i in range(2,9)),theory[:7]))
        rules={}; stats=None; notes=[]
        if basic and not (basic_dev/"pool_open_scores/complete.json").exists():
            notes.append("Original Base 256 development score files or manifest unavailable at configured path.")
        else:
            pairs=[]
            for g in ([0] if basic else [0,1]):
                if basic:
                    folder=basic_dev/"pool_open_scores"
                    meta=read(folder/"complete.json")
                    first,last=0,N
                    a,b=(scores(folder/(k+".npy"),meta["score_sha256"][k],(meta["n"],meta["n"]))[:,:N] for k in ("eps","z0"))
                else:
                    meta=read(f/f"dev_scores_gpu{g}_complete.json")
                    assert meta["complete"]
                    first,last=meta["first"],meta["last"]
                    a,b=(scores(f/"development_scores"/f"{k}_gpu{g}.npy",meta["score_sha256"][k],(last-first,N)) for k in ("eps","z0"))
                pairs.append((first,a,b))
            rules,stats=dev_calibration(pairs,cuts)
            stats["sphere_std"]=1/math.sqrt(d)
        grid=basic_grid if basic else f/"development_grid_counts.npz"
        if grid.is_file():
            assert sha(grid)==(p["development_grid_sha256"] if basic else official["grid_sha256"])
            with np.load(grid,allow_pickle=False) as g:
                e,z=g["eps_cutoffs"],g["z0_cutoffs"]; tr=g["true"]; wrong=g["same"]+g["cross"]
                assert tr[0,0]==N and wrong[0,0]==DEV_WRONG
                ids=np.argwhere(np.isfinite(e[:,None])&np.isfinite(z[None,:])&(wrong==0)&(tr>0))
                i,j=min(ids,key=lambda ij:(-tr[tuple(ij)],e[ij[0]],z[ij[1]]))
                assert (e[i],z[j],tr[i,j])==(official["eps_cutoff"],official["z0_cutoff"],official["development_true"])
                if "eps_dev0" not in rules:
                    valid=np.flatnonzero(np.isfinite(e)&(wrong[:,0]==0))
                    ix=min(valid,key=lambda k:(-tr[k,0],e[k]))
                    rules["eps_dev0"]=dict(eps=float(e[ix]),z0=-1.,dev_true=int(tr[ix,0]),source="original finite grid")
                    for n in BUDGETS:
                        valid=np.flatnonzero(np.isfinite(z)&(wrong[0,:]<=n))
                        if len(valid):
                            jx=min(valid,key=lambda k:(-tr[0,k],z[k]))
                            rules[f"z_dev{n}"]=dict(eps=-1.,z0=float(z[jx]),dev_true=int(tr[0,jx]),dev_wrong=int(wrong[0,jx]),source="original finite grid")
        else:
            notes.append("Joint grid unavailable at configured path; using the original protocol's frozen AND pair.")
        if basic and "eps_dev0" not in rules:
            # Values recovered from the hash-matched local copy of the original grid.
            assert p["development_grid_sha256"]=="15b585e26fbe49078d7a7a4e7c7fcc7225fc9a33369d1b9f0381d318a08e42a5"
            for key,e,z,nt,nw in (
                ("eps_dev0",.013246667999513856,-1.,10224,0),
                ("z_dev0",-1.,.8173843228833692,9672,0),
                ("z_dev10",-1.,.8093831534443081,9828,2),
                ("z_dev104847",-1.,.6677048588593563,10240,25316),
            ):
                rules[key]=dict(eps=e,z0=z,dev_true=nt,dev_wrong=nw,source="hash-matched original finite grid")
        rules["and_dev0"]=dict(eps=official["eps_cutoff"],z0=official["z0_cutoff"],dev_true=official["development_true"])
        rules["eps_theory_1e-8"]=dict(eps=theory[6],z0=-1.)
        post=root/"dino100k_postprocess_20261126_v1"
        ps=read(post/"summary.json") if basic else None
        ix=np.array([v["index"] for v in p["queries"]]); assert len(ix)==100
        result={}
        for c in CONDITIONS:
            folder=(f if c=="clean" else post/c) if basic else f/c
            ref=(s if c=="clean" else ps["conditions"][c]) if basic else s["results"][c]
            x,y=(scores(folder/f"{k}_scores.npy",ref["score_sha256"][k],(100000,100)) for k in ("eps","z0"))
            r={k:tally((x>=v["eps"])&(y>=v["z0"]),ix) for k,v in rules.items()}
            for k,mask in (("eps",x>=official["eps_cutoff"]),("z0",y>=official["z0_cutoff"])):
                assert tally(mask,ix)==[ref["results"][k][v] for v in ("true","wrong","any_wrong_queries")]
            assert r["and_dev0"]==[ref["results"]["and"][v] for v in ("true","wrong","any_wrong_queries")]
            if c=="clean":
                r["alpha_sweep"]=[tally(x>=tau,ix) for tau in theory]
            result[c]=r
        yield dict(system=name,d=d,alphas=ALPHAS,theory=theory,rules=rules,stats=stats,notes=notes,results=result,
                   postprocess_macro={k:np.mean([result[c][k] for c in CONDITIONS[1:]],axis=0).tolist() for k in rules})


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=Path("E:/XYR-RAE/results"))
    ap.add_argument("--basic-dev",type=Path,default=Path("E:/noiseprints-rae-results/tenk_two_route_20261120_v1/dinov2"))
    ap.add_argument("--basic-grid",type=Path,default=Path("tenk_and_grid_counts_20261121.npz"))
    ap.add_argument("--output",type=Path)
    args=ap.parse_args()
    assert choose(np.array([.1,.2,.2]),1)>.2 and choose(np.array([.1,.2,.3]),1)>.2
    records=[]
    for row in run(args.root,args.basic_dev,args.basic_grid):
        records.append(row)
        print(json.dumps(row,allow_nan=False,separators=(",",":")),flush=True)
    if args.output:
        args.output.write_text(json.dumps(records,indent=2,allow_nan=False),encoding="utf-8")

