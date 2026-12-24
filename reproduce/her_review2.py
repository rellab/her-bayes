"""2 回目の査読コメントへの確認 (EXPERIMENT_PLAN_her_review2.md)。<vb-srm> her_review2.py P|L|Q|I N ; T"""
import inspect, json, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import multiprocessing as mp
import numpy as np
from scipy import integrate, optimize, special
import her_between as b, her_fast as f, her_group as g, her_ref as r, her_robust as rb
from her_review import AL, BP, base, obs, qt, rd
import her_std
G = special.gammainc; GC = special.gammaincc


def patched(fn, *reps):
    """fn のソースの一部だけを差し替えた関数。"""
    s = inspect.getsource(fn)
    for a, c in reps: assert s.count(a) == 1, a; s = s.replace(a, c)
    d = dict(g.__dict__); exec(s, d); return d[fn.__name__]


LIM = "rmax > 50000"
def indep_with(*reps):
    d = dict(g.__dict__); d["_indep"] = patched(g._indep, *reps); s = inspect.getsource(g.vb_indep); exec(s, d); return d["vb_indep"], d
indep_big, _ = indep_with((LIM, "rmax > 400000"))


def pstep(al, xi, end): return np.clip((GC(al, xi) - GC(al, xi * end)) / np.maximum(GC(al, xi), 1e-300), 0, 1)


def summ(y, R, sc, K):
    """潜在変数からの Y の標本: 点推定ではなく条件付き確率の平均で対数スコアを出すため sc は log P(Y=y|・) の配列。"""
    l, u = np.quantile(y[0], [.05, .95], method="inverted_cdf"); return dict(ls=float(special.logsumexp(sc) - np.log(len(sc))), lo=float(l), hi=float(u), cov=int(l <= y[1] <= u), R95=float(np.quantile(R, .95, method="inverted_cdf")))


def binlp(y, n, p): return np.where(y <= n, special.gammaln(n + 1) - special.gammaln(y + 1) - special.gammaln(np.maximum(n - y, 0) + 1) + special.xlogy(y, p) + special.xlog1py(np.maximum(n - y, 0), -p), -np.inf)


def jobP(k):
    D, end, y = obs(k); al = json.loads(k[3]); a = np.array(al, float); bp = BP(al); K = D.K; n = 20000; rng = np.random.default_rng(1600000 + sum(map(ord, "".join(map(str, k))))); o = dict(key=k, K=K, y=y)
    def par(w, be, R): return dict(rb.sc(w, be, al, R, K, {"all": (end, y)}, rng)["all"], R95=float(np.quantile(R, .95, method="inverted_cdf")), R95par=float(np.quantile(rng.poisson(np.minimum((w * GC(a, be)).sum(1), 1e15)), .95, method="inverted_cdf")))
    q = g.vb_n(D, al, bp); w, be, R = r.samp_n(q, K, al, bp, n, rng); o["i_par"] = par(w, be, R)
    x = np.exp(q["lx"](f.xr(R))); ab = np.array(bp[0]) + a * x[:, :2]; xi = ab / (np.array(bp[1]) + x[:, 2:]); c = 1 + x[:, :2]
    v = np.exp(special.digamma(c) - special.digamma(c.sum(1, keepdims=True)) + a * (special.digamma(ab) - np.log(ab))) * GC(a, xi); p = np.clip((v * pstep(a, xi, end)).sum(1) / v.sum(1), 0, 1)
    Ri = np.round(R); o["i_lat"] = summ((rng.binomial(Ri.astype(np.int64), p), y), Ri, binlp(y, Ri, p), K)
    q = g.vb_indep(D, al, bp); w, be, R = r.samp_indep(q, K, al, bp, n, rng); o["iii_par"] = par(w, be, R); Rk, pk = [], []
    for j, c in enumerate(q["comp"]):
        rr = rng.choice(len(c["qR"]), n, p=c["qR"] / c["qR"].sum()); bb = np.exp(np.interp(f.xr(rr), f.xr(q["nd"]), np.log(c["bb"]))); Rk.append(rr); pk.append(pstep(a[j], (bp[0][j] + a[j] * (c["Kk"] + rr)) / bb, end))
    s = np.arange(y + 1.0); L = special.logsumexp(binlp(s[None], Rk[0][:, None], pk[0][:, None]) + binlp(y - s[None], Rk[1][:, None], pk[1][:, None]), axis=1)
    o["iii_lat"] = summ((rng.binomial(Rk[0], pk[0]) + rng.binomial(Rk[1], pk[1]), y), Rk[0] + Rk[1], L, K); return o


def synobs(c, j, F):
    x = b.simulate(c, np.random.default_rng(50000 + 1000 * int(c[1]) + j)); t = x[x <= .8] / .8
    return g.Obs(t=t) if F == "T" else g.Obs(edges=np.linspace(0, 1, 11), x=np.histogram(t, np.linspace(0, 1, 11))[0])


def r95(q):
    p = np.ones(1)
    for c in q["comp"]: p = np.convolve(p, c["qR"]) if len(p) * len(c["qR"]) < 1e8 else __import__("scipy.signal").signal.fftconvolve(p, c["qR"])
    return qt(p)


def jobL(k):
    al = json.loads(k[3]); D = synobs(k[1], k[2], k[0]) if k[1] in ("S1", "S2", "S3") else obs(k)[0]; q = g.vb_indep(D, al, BP(al)); o = dict(key=k, K=D.K, Rmax=q["Rmax"], tail=max(q["tails"]), hit=int(max(q["tails"]) >= f.TAIL), q=r95(q), bound=float(q["bound"]))
    if o["hit"]: q = indep_big(D, al, BP(al)); o["big"] = dict(Rmax=q["Rmax"], tail=max(q["tails"]), q=r95(q), bound=float(q["bound"]))
    return o


def jobQ(a):
    sy, fr, pn, al = a; t, end, y = her_std.load(sy, fr); mb, pb = r.bprior(al, 1.0, *rb.PR[pn]); K = len(t); A = np.array(al, float)
    L = lambda x: float(r.logpost(np.array([[x]]), t, 1.0, A, (np.array(mb), np.array(pb)))[0][0]); x = np.linspace(-20, 12, 3201); v = np.array([L(u) for u in x]); m = x[v.argmax()]; M = v.max(); keep = x[v > M - 40]
    z, e = integrate.quad(lambda u: np.exp(L(u) - M), keep[0], keep[-1], points=[m], limit=500, epsabs=0, epsrel=1e-10); return dict(key=a, logz=float(M + np.log(z) + special.gammaln(K) + mb[0] * np.log(pb[0]) - special.gammaln(mb[0])), rel=e / z, lo=float(keep[0]), hi=float(keep[-1]))


INI_N = ("nodes, sol, fv, nc, its, best, R = [], [], [], 0, 0, -np.inf, 0", "x = X0; nodes, sol, fv, nc, its, best, R = [], [], [], 0, 0, -np.inf, 0")
INI_C = ("    mean = D.pts.sum() / K; Lk", "    rr = RR0; mean = D.pts.sum() / K; Lk")


def jobI(a):
    sy, fr, al = a; D, _, _ = obs(("T", sy, fr)); bp = BP(al); K = D.K; rng = np.random.default_rng(1700000 + 1000 * b.SYS.index(sy) + int(100 * fr) + 7 * al[0] + al[1]); vn = patched(g.vb_n, INI_N); vc, dc = indep_with(INI_C); o = dict(key=a, i=[float(g.vb_n(D, al, bp)["bound"])], iii=[float(g.vb_indep(D, al, bp)["bound"])], nc=[0, 0])
    for _ in range(5):
        p = rng.uniform(.05, .95, (K, 1)) if rng.random() < .5 else special.expit(rng.normal(0, 5) * (D.t[:, None] - rng.random())); P = np.clip(np.concatenate([p, 1 - p], 1), .01, .99)
        vn.__globals__["X0"] = np.concatenate([P.sum(0), P.T @ D.t]); q = vn(D, al, bp); o["i"].append(float(q["bound"])); o["nc"][0] += q["notconv"] > 0
        dc["_indep"].__globals__["RR0"] = P.copy(); q = vc(D, al, bp); o["iii"].append(float(q["bound"])); o["nc"][1] += q["notconv"]
    return o


def jobV(k):
    D, end, y = obs(k); al = json.loads(k[3]); bp = BP(al); K = D.K; sd = 1800000 + 1000 * b.SYS.index(k[1]) + int(100 * k[2]) + 7 * al[1] + (k[0] == "G"); rng = np.random.default_rng(sd); vn = patched(g.vb_n, INI_N); vc, dc = indep_with(INI_C); M = len(D.n)
    Q = dict(i=[g.vb_n(D, al, bp)], iii=[g.vb_indep(D, al, bp)])
    for _ in range(5):
        p = rng.uniform(.05, .95, (M, 1)) if rng.random() < .5 else special.expit(rng.normal(0, 5) * (D.mid[:, None] - rng.random())); P = np.clip(np.concatenate([p, 1 - p], 1), .01, .99); W = P * D.n[:, None]
        vn.__globals__["X0"] = np.concatenate([W.sum(0), W.T @ D.mid]); Q["i"].append(vn(D, al, bp)); dc["_indep"].__globals__["RR0"] = P.copy(); Q["iii"].append(vc(D, al, bp))
    o = dict(key=k, K=K)
    for m, sm in (("i", r.samp_n), ("iii", r.samp_indep)):
        B_ = [float(q["bound"]) for q in Q[m]]; o[m] = dict(bounds=B_, nc=[q["notconv"] for q in Q[m]])
        for n, q in (("first", Q[m][0]), ("best", Q[m][int(np.argmax(B_))])): rs = np.random.default_rng(sd + 1); o[m][n] = rb.sc(*sm(q, K, al, bp, 20000, rs)[:2], al, sm(q, K, al, bp, 20000, np.random.default_rng(sd + 1))[2], K, {"all": (end, y)}, np.random.default_rng(sd + 2))
    return o


def jobW(a):
    """V の追補: I の初期値 (同じ種) で (1,4) を解き、最良の解を V と同じ乱数で採点する。"""
    sy, fr = a; al = [1, 4]; k = ("T", sy, fr, "[1, 4]"); D, end, y = obs(k); bp = BP(al); K = D.K; rng = np.random.default_rng(1700000 + 1000 * b.SYS.index(sy) + int(100 * fr) + 7 * al[0] + al[1]); vn = patched(g.vb_n, INI_N); vc, dc = indep_with(INI_C); Q = dict(i=[g.vb_n(D, al, bp)], iii=[g.vb_indep(D, al, bp)]); sd = 1800000 + 1000 * b.SYS.index(sy) + int(100 * fr) + 28
    for _ in range(5):
        p = rng.uniform(.05, .95, (K, 1)) if rng.random() < .5 else special.expit(rng.normal(0, 5) * (D.t[:, None] - rng.random())); P = np.clip(np.concatenate([p, 1 - p], 1), .01, .99)
        vn.__globals__["X0"] = np.concatenate([P.sum(0), P.T @ D.t]); Q["i"].append(vn(D, al, bp)); dc["_indep"].__globals__["RR0"] = P.copy(); Q["iii"].append(vc(D, al, bp))
    o = dict(key=k, K=K)
    for m, sm in (("i", r.samp_n), ("iii", r.samp_indep)):
        B_ = [float(q["bound"]) for q in Q[m]]; q = Q[m][int(np.argmax(B_))]; z = sm(q, K, al, bp, 20000, np.random.default_rng(sd + 1)); o[m] = dict(bounds=B_, best=rb.sc(*z[:2], al, z[2], K, {"all": (end, y)}, np.random.default_rng(sd + 2)))
    return o


def jobT(k):
    D, _, _ = obs(k); al = json.loads(k[3]); t = her_std.load(k[1], k[2])[0]; bp = BP(al); m = lambda fn: float(np.median([rb.run(fn, t, 1., al, bp)[1] for _ in range(3)])); return dict(key=k, i=m(r.vb_n), iii=m(r.vb_indep))


def job(a): return globals()["job" + a[0]](a[1])


if __name__ == "__main__":
    k = sys.argv[1]; p = f"results/her_review2_{k}.jsonl"; assert not os.path.exists(p); B = list(base()); RC = [(d["sys"], d["frac"]) for d in rd("her_nuts_fix")]
    if k in ("P", "V"): J = B
    if k == "L": J = B + [("T", *c, a) for c in RC for a in ("[1, 2, 4]", "[1, 2, 4, 8]")] + [("G", *c, "[1, 2, 4, 8]") for c in RC] + [(F, c, j, "[1, 4]" if c == "S2" else "[1, 2]") for F in "TG" for c in ("S1", "S2", "S3") for j in range(200)]
    if k == "Q": J = [(d["sys"], d["frac"], pn, json.loads(a)) for d in rd("her_std_quad") if d["K"] < 84 for pn, z in d["res"].items() for a, v in z.items() if not v["ok"]]
    if k == "I": J = [(d["sys"], d["frac"], al) for d in rd("her_std_quad") if d["K"] < 84 for al in b.SHAPES if len(al) == 2]
    if k == "W": J = [(d["key"][0], d["key"][1]) for d in rd("her_review2_I") if d["key"][2] == [1, 4]]
    if k == "T": J = [q for q in B if q[0] == "T"]
    print(len(J), flush=True); t0 = time.time()
    with open(p, "w") as fo:
        def put(i, o): fo.write(json.dumps(o) + "\n"); fo.flush(); print(i + 1, len(J), round(time.time() - t0), flush=True)
        if k == "T":
            for i, q in enumerate(J): put(i, jobT(q))
        else:
            with mp.get_context("spawn").Pool(int(sys.argv[2]), maxtasksperchild=20) as P:
                for i, o in enumerate(P.imap_unordered(job, [(k, q) for q in J])): put(i, o)
