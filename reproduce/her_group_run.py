"""グループデータの本番 (EXPERIMENT_PLAN_her_group16.md)。
<vb-srm> her_group_run.py base real|synth N ; base many    <vb-nuts> her_group_run.py nuts real|synth N ; nuts many    smoke: base|nuts smoke"""
import json, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np
import her_between as b, her_group as g, her_ref as r, her_robust as rb
MODE, NB = sys.argv[1] if len(sys.argv) > 1 else "", 10


def one(D, end, y, al, prs, seed, Rt=None, full=True):
    """full=False なら VB だけ (4 成分・時間の計測)。"""
    o = dict(err=[]); S = lambda w, be, R=None: rb.sc(w, be, al, R, D.K, {"all": (end, y)}, rng, Rt); rng = np.random.default_rng(seed)
    def gd(n, fn):
        try: o[n] = fn()
        except Exception as e: o["err"].append(f"{n}: {type(e).__name__} {e}"[:200])
    if MODE == "nuts":
        def f(i, p): w, be, z = g.nuts(D, al, r.bprior(al, 1.0, *rb.PR[p]), seed + i); return dict(S(w, be), **z)
        for i, p in enumerate(prs): gd(f"nuts.{p}", lambda: f(i, p))
        return o
    if full:
        def ml():
            (w, be, i), T = rb.run(g.fit, D, al, None, end, rng); x = i.pop("x"); a = dict(S(w, be), time=T, **i)
            (W, B, j), T2 = rb.run(g.boot, D, al, w, be, x, end, 1000, rng); o["pb"] = dict(S(W, B), time=T + T2, **j); return a
        gd("ml", ml)
    for p in prs:
        bp = r.bprior(al, 1.0, *rb.PR[p])
        def mp(): (w, be, i), T = rb.run(g.fit, D, al, bp, end, rng); i.pop("x"); return dict(S(w, be), time=T, **i)
        def vi(): q, T = rb.run(g.vb_n, D, al, bp); return dict(S(*r.samp_n(q, D.K, al, bp, 20000, rng)), time=T, bound=q["bound"], nc=q["notconv"])
        def v3(): q, T = rb.run(g.vb_indep, D, al, bp); return dict(S(*r.samp_indep(q, D.K, al, bp, 20000, rng)), time=T, bound=q["bound"], nc=q["notconv"])
        if full: gd(f"map.{p}", mp)
        gd(f"i.{p}", vi); gd(f"iii.{p}", v3)
    return o


def real(a):
    sy, fr = a; D, end, y = g.load(sy, fr); s = 1100000 + 1000 * b.SYS.index(sy) + int(100 * fr)
    return dict(sys=sy, frac=fr, K=D.K, days=len(D.xall), y=y, end=end, fix={str(al): one(D, end, y, al, list(rb.PR), s + 10 * al[-1]) for al in ([1, 2], [1, 4])})


def many(a):
    sy, fr = a; D, end, y = g.load(sy, fr); s = 1200000 + 1000 * b.SYS.index(sy) + int(100 * fr)
    return dict(sys=sy, frac=fr, K=D.K, days=len(D.xall), y=y, fix={str(al): one(D, end, y, al, ["main"], s + 10 * al[-1], full=False) for al in ([1, 2, 4, 8], [1, 4])})


def synth(a):
    c, j = a; x = b.simulate(c, np.random.default_rng(50000 + 1000 * int(c[1]) + j)); t = x[x <= .8] / .8; y = int(((x > .8) & (x <= 2)).sum()); al = [1, 4] if c == "S2" else [1, 2]
    D = g.Obs(edges=np.linspace(0, 1, NB + 1), x=np.histogram(t, np.linspace(0, 1, NB + 1))[0]); R = len(x) - len(t)
    return dict(sc=c, j=j, K=D.K, y=y, Rtrue=R, fix={str(al): one(D, 2.5, y, al, ["main"], 1300000 + 10000 * int(c[1]) + 10 * j, R)})


RC = [(y, f) for f in (.7, .5, .3) for y in b.SYS[::-1]]
JOBS = {"real": (real, RC), "many": (many, RC), "synth": (synth, [(c, j) for c in ("S1", "S2", "S3") for j in range(200)])}
if __name__ == "__main__":
    k = sys.argv[2]
    if k == "smoke": print(json.dumps(synth(("S2", 5000)))[:1500]); sys.exit()          # 本番に無い番号
    fn, J = JOBS[k]; p = f"results/her_group_{MODE}_{k}.jsonl"; assert not os.path.exists(p); t0 = time.time()
    with open(p, "w") as fo:
        def put(o, i): fo.write(json.dumps(o) + "\n"); fo.flush(); print(i + 1, len(J), round(time.time() - t0), flush=True)
        if k == "many":
            for i, a in enumerate(J): put(fn(a), i)
        else:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(int(sys.argv[3]), maxtasksperchild=10) as P:
                for i, o in enumerate(P.imap_unordered(fn, J)): put(o, i)
