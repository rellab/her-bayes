"""査読コメントへの確認 (EXPERIMENT_PLAN_her_review.md)。<vb-nuts> her_review.py A N ; <vb-srm> her_review.py B N | C N"""
import json, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import multiprocessing as mp
import numpy as np
from scipy import integrate, optimize, special, stats
import her_between as b, her_fast as f, her_group as g, her_ref as r, her_robust as rb
from her_std import load
AL = ([1, 2], [1, 4]); BP = lambda al: r.bprior(al, 1.0, 2, 1)
rd = lambda n: [json.loads(l) for l in open(f"results/{n}.jsonl")]


def base():
    """(形式, sys, frac, 形状) -> 本番の NUTS の記録"""
    o = {}
    for d in rd("her_nuts_fix"):
        for a, z in d["fix"]["main"].items(): o["T", d["sys"], d["frac"], a] = z
    for d in rd("her_group_nuts_real"):
        for a, z in d["fix"].items(): o["G", d["sys"], d["frac"], a] = z["nuts.main"]
    return o


def obs(k):
    if k[0] == "T": t, end, y = load(k[1], k[2]); return g.Obs(t=t), end, y
    return g.load(k[1], k[2])


def nuts99(D, al, bp, seed):
    """her_group.nuts の target だけを 0.99 に替える。"""
    import numpyro.infer as I
    o = I.NUTS; I.NUTS = lambda m, target_accept_prob: o(m, target_accept_prob=.99)
    try: return g.nuts(D, al, bp, seed)
    finally: I.NUTS = o


def jobA(a):
    i, k = a; D, end, y = obs(k); al = json.loads(k[3]); w, be, z = nuts99(D, al, BP(al), 1500000 + i)
    return dict(key=k, K=D.K, **rb.sc(w, be, al, None, D.K, {"all": (end, y)}, np.random.default_rng(1500000 + i)), **z)


def jobB(a):
    k, qs = a; D, end, y = obs(k); al = np.array(json.loads(k[3]), float); m = len(al); K = D.K; mb, pb = (np.asarray(v, float) for v in BP(json.loads(k[3]))); c = np.r_[np.zeros(m - 1), np.log(al)]
    def L(x):
        x = np.clip(x, -300, 300); la, yy, lv, l1 = g._split(x, m); be = np.exp(yy); lg = np.stack([D.cell(al[j], be[:, j:j + 1])[0] for j in range(m)], 2); F = (np.exp(la) * special.gammainc(al, be)).sum(1)
        with np.errstate(all="ignore"): v = (D.n * special.logsumexp(la[:, None] + lg, axis=2)).sum(1) + (lv + np.arange(m - 1, 0, -1) * l1).sum(1) + (mb * yy - pb * be).sum(1) - K * np.log(F)
        return np.where(np.isfinite(v), v, -np.inf), F
    M = max(-optimize.minimize(lambda z: -max(L(z[None])[0][0], -1e10), c + s, method="Nelder-Mead", options=dict(maxiter=4000)).fun for s in (0, 1, -1)); Q = np.array([v for q in qs for v in (q - 1, q)])
    def fn(z):
        l, F = L(z + c); e = np.where(l > -np.inf, np.exp(l - M), 0.0); return np.concatenate([e[:, None], e[:, None] * np.nan_to_num(stats.nbinom.cdf(Q[None], K, np.clip(F, 1e-300, 1)[:, None]))], 1)
    o = integrate.cubature(fn, [-np.inf] * 3, [np.inf] * 3, rule="genz-malik", rtol=1e-4, atol=0, max_subdivisions=20000)
    p = o.estimate[1:] / o.estimate[0]; return dict(key=k, K=K, q=qs, below=p[::2].tolist(), at=p[1::2].tolist(), ok=o.status == "converged")


def qt(p, R=None):
    R = np.arange(len(p)) if R is None else R; c = np.cumsum(p) / p.sum(); return [float(R[np.searchsorted(c, u)]) for u in (.5, .95)]


def jobC(k):
    D, end, y = obs(k); al = json.loads(k[3]); bp = BP(al); o = dict(key=k, K=D.K)
    for n, kw in (("old", {}), ("new", dict(ratio=1.05, tail=1e-8))): q = g.vb_n(D, al, bp, **kw); o["i_" + n] = dict(q=qt(q["p"], q["R"]), bound=q["bound"], Rmax=q["Rmax"], nc=q["notconv"])
    T0, d0 = f.TAIL, g._indep.__defaults__
    for n in ("old", "new"):
        if n == "new": f.TAIL = T0 / 1000; g._indep.__defaults__ = tuple(1.05 if v == 1.25 else v for v in d0)
        q = g.vb_indep(D, al, bp); p = np.ones(1)
        for c in q["comp"]: p = np.convolve(p, c["qR"])
        o["iii_" + n] = dict(q=qt(p), bound=q["bound"], Rmax=q["Rmax"], tails=q["tails"], nc=q["notconv"])
    f.TAIL = T0; g._indep.__defaults__ = d0; return o


def jobD(a):
    sy, fr = a; D, _, _ = obs(("T", sy, fr)); return dict(key=("sel", sy, fr), K=D.K, bound={str(al): g.vb_n(D, al, BP(al), ratio=1.05, tail=1e-8)["bound"] for al in b.SHAPES if len(al) <= 2})


def job(a): return globals()["job" + a[0]](a[1])


if __name__ == "__main__":
    k, n = sys.argv[1], int(sys.argv[2]); B = base(); p = f"results/her_review_{k}.jsonl"; assert not os.path.exists(p); K = {("T", d["sys"], d["frac"]): d["K"] for d in rd("her_nuts_fix")} | {("G", d["sys"], d["frac"]): d["K"] for d in rd("her_group_base_real")}
    if k == "A": J = [("A", v) for v in enumerate(sorted(q for q, z in B.items() if z["div"] > 0))]
    if k == "B": J = [("B", (q, [z["resid"]["q"][i] for i in (1, 2, 3)])) for q, z in B.items() if K[q[:3]] < 84]
    if k == "C": J = [("C", q) for q in B] + [("D", (q[1], q[2])) for q, v in K.items() if q[0] == "T" and v < 84]
    print(len(J), flush=True); t0 = time.time()
    with open(p, "w") as fo, mp.get_context("spawn").Pool(n, maxtasksperchild=10) as P:
        for i, o in enumerate(P.imap_unordered(job, J)): fo.write(json.dumps(o) + "\n"); fo.flush(); print(i + 1, len(J), round(time.time() - t0), flush=True)
