"""本番 (EXPERIMENT_PLAN_her_robust.md)。実行: <python> her_robust.py real N | synth N | timeR | timeS   結果は results/her_robust_*.jsonl (上書きしない)"""
import math, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import numpy as np
import her_between as b, her_ref as r, srm_bayes as s
from her_between_timing import cut

PR = {"main": (2, 1), "sh1": (1, 1), "sh4": (4, 1), "sc2": (2, 2)}; NS = 20000; B = 1000; KII = 60
clk = time.perf_counter


def sc(w, be, al, R, K, win, rng, Rtrue=None):
    if R is None: R = rng.poisson(np.minimum(np.repeat((w * b.special.gammaincc(np.asarray(al, float), be)).sum(1), max(1, NS // len(w))), 1e15))
    o = b.score(w, be, al, 1.0, win, rng, R, Rtrue=Rtrue); o["over"] = [float(np.mean(R > c * K)) for c in (5, 10, 20)]; return o


def run(fn, *a, **k): t0 = clk(); q = fn(*a, **k); return q, clk() - t0


def bayes(t, al, bp, win, rng, seed, Rtrue, ii=False):
    K = len(t); o = {}; S = lambda w, be, R=None: sc(w, be, al, R, K, win, rng, Rtrue); end = win["all"][0]
    (w, be, i), T = run(r.fit, t, 1., al, bp, end, rng); i.pop("x"); o["map"] = dict(S(w, be), time=T, **i)
    q, T = run(r.vb_n, t, 1., al, bp); o["i"] = dict(S(*r.samp_n(q, K, al, bp, NS, rng)), time=T, bound=q["bound"], nc=q["notconv"])
    q, T = run(r.vb_indep, t, 1., al, bp); o["iii"] = dict(S(*r.samp_indep(q, K, al, bp, NS, rng)), time=T, bound=q["bound"], nc=q["notconv"])
    if ii: q, T = run(r.vb_pair, t, 1., al, bp); o["ii"] = dict(S(*r.samp_pair(q, K, al, bp, NS, rng)), time=T, bound=q["bound"], nc=q["notconv"])
    q, T = run(r.demc, t, 1., al, bp, seed=seed); X = q["x"].reshape(-1, 2 * len(al) - 1); X = X[rng.choice(len(X), NS)]
    o["mcmc"] = dict(S(*r.draws(X, t, 1., al, bp, rng)), time=T, nc=q["notconv"], rhat=q["rhat"], ess=q["ess"])
    g, T = run(r.grid, t, 1., al, bp, rng=rng); o["grid"] = dict(S(*r.draws(g["x"], t, 1., al, bp, rng)), time=T, logz=g["logz"]); return o


def select(t, bp_of, win, rng, seed):
    K = len(t); C = {"i": {}, "iii": {}, "grid": {}}; T = dict.fromkeys(C, 0.0); D = {}; end = win["all"][0]
    for al in b.SHAPES:
        k = str(al); bp = bp_of(al); m = len(al)
        q, d = run(r.vb_n, t, 1., al, bp); T["i"] += d; C["i"][k] = q["bound"]; D["i", k] = q
        if m > 1: q, d = run(r.vb_indep, t, 1., al, bp)
        T["iii"] += d; C["iii"][k] = q["bound"]; D["iii", k] = q
        t0 = clk(); mc = r.demc(t, 1., al, bp, seed=seed) if m == 3 else None; g = r.grid(t, 1., al, bp, mc, rng=rng); T["grid"] += clk() - t0; C["grid"][k] = g["logz"]; D["grid", k] = g["x"]
    o = {}
    for n in C:
        k = max(C[n], key=C[n].get); al = b.json.loads(k); bp = bp_of(al); q = D[n, k]
        z = r.draws(q, t, 1., al, bp, rng) if n == "grid" else r.samp_n(q, K, al, bp, NS, rng) if n == "i" or len(al) == 1 else r.samp_indep(q, K, al, bp, NS, rng)
        o[n] = dict(sc(*z[:2], al, z[2], K, win, rng), shape=al, time=T[n])
    o["crit"] = C; return o


def cell(t, win, fixed, seed, real, Rtrue=None):
    K = len(t); rng = np.random.default_rng(seed); out = dict(K=K, ml={}, fix={}, sel={}, err=[]); end = win["all"][0]
    def guard(n, fn):
        try: return fn()
        except Exception as e: out["err"].append(f"{n}: {type(e).__name__} {e}"[:200])
    F = {}
    def mlb(al, tag):
        w, be, i, T = F[str(al)]; z = {k: v for k, v in i.items() if k != "x"}; a = dict(sc(w, be, al, None, K, win, rng, Rtrue), time=T, shape=al, **z)
        (w2, b2, j), T2 = run(r.boot, t, 1., al, w, be, i["x"], end, B, rng); out["ml"][tag] = dict(ml=a, pb=dict(sc(w2, b2, al, None, K, win, rng, Rtrue), time=T + T2, shape=al, **j))
    for al in (b.SHAPES if real else fixed):
        (w, be, i), T = run(r.fit, t, 1., al, None, end, rng); F[str(al)] = (w, be, i, T)
    for al in fixed: guard("ml" + str(al), lambda: mlb(al, str(al)))
    if real:
        al = max(b.SHAPES, key=lambda a: F[str(a)][2]["obj"] - 2 * len(a)); guard("aic", lambda: mlb(al, "aic"))
    for pn, (sh, sl) in PR.items():
        bp_of = lambda a: r.bprior(a, 1.0, sh, sl); out["fix"][pn] = {}
        for al in fixed:
            z = guard(f"{pn}{al}", lambda: bayes(t, al, bp_of(al), win, rng, seed + 1, Rtrue, real and pn == "main" and K <= KII))
            if z: out["fix"][pn][str(al)] = z
        if real:
            z = guard(f"sel {pn}", lambda: select(t, bp_of, win, rng, seed + 2))
            if z: out["sel"][pn] = z
    return out


def real_job(a):
    sy, fr = a; t0 = time.time(); d = s.Data.read(f"data/musa/{sy}.csv"); t, tc = cut(sy, fr); K = len(t); e = tc + .25 * (d.te - tc)
    win = {"all": (d.te / tc, len(d.t) - K), "q25": (e / tc, int((d.t[K:] <= e).sum()))}
    return dict(sys=sy, frac=fr, y={k: v[1] for k, v in win.items()}, **cell(t / tc, win, b.FIX, 300000 + 1000 * b.SYS.index(sy) + int(100 * fr), True), wall=time.time() - t0)


def synth_job(a):
    c, j = a; t0 = time.time(); x = b.simulate(c, np.random.default_rng(50000 + 1000 * int(c[1]) + j)); t = x[x <= .8]; y = int(((x > .8) & (x <= 2)).sum())
    return dict(sc=c, j=j, y=y, Rtrue=len(x) - len(t), **cell(t / .8, {"all": (2.5, y)}, ([1, 4],) if c == "S2" else ([1, 2],), 400000 + 1000 * int(c[1]) + j, False, len(x) - len(t)), wall=time.time() - t0)


# ---------------------------------------------------------------- 実験 C (単独で、1 件ずつ)
NEW = {"S4": (100, [1, 2, 4], [.3, .3, .4], [.2, .6, 1.2]), "S5": (150, [1, 2, 4, 8], [.25] * 4, [.2, .5, .9, 1.4]), "S6": (400, [1, 2], [.5, .5], [.3, 1.0])}


def newdata(c, j, base=700000):
    om, al, p, mu = NEW[c]; rng = np.random.default_rng(base + 1000 * int(c[1]) + j)
    n = rng.poisson(om); z = rng.choice(len(al), n, p=p); return np.sort(rng.gamma(np.array(al)[z], (np.array(mu) / al)[z])), al


def tcell(t, al, win, seed, Rtrue=None, short=5):
    K = len(t); rng = np.random.default_rng(seed); bp = r.bprior(al); m = len(al); S = lambda z: sc(*z[:2], al, z[2], K, win, rng, Rtrue); o = dict(K=K, al=al)
    for n, fn, sm in (("i", r.vb_n, r.samp_n), ("iii", r.vb_indep, r.samp_indep)):
        Q = [run(fn, t, 1., al, bp) for _ in range(3)]; T = float(np.median([v[1] for v in Q])); o[n] = dict(S(sm(Q[0][0], K, al, bp, NS, rng)), time=T, nc=Q[0][0]["notconv"]); o["short_" + n] = []
        for q in range(short):
            t0 = clk(); mc = r.demc(t, 1., al, bp, seed=seed + 10 + q, nmax=10 ** 6, deadline=t0 + T); X = mc["x"].reshape(-1, 2 * m - 1); X = X[rng.choice(len(X), NS)]
            o["short_" + n].append(dict(S(r.draws(X, t, 1., al, bp, rng)), time=mc["tloop"] - t0, steps=mc["steps"], rhat=float(min(mc["rhat"], 1e9))))
    q, T = run(r.demc, t, 1., al, bp, seed=seed + 5); X = q["x"].reshape(-1, 2 * m - 1); X = X[rng.choice(len(X), NS)]; o["mcmc"] = dict(S(r.draws(X, t, 1., al, bp, rng)), time=T, nc=q["notconv"]); return o


def timeR(a):
    sy, fr, al = a; d = s.Data.read(f"data/musa/{sy}.csv"); t, tc = cut(sy, fr); return dict(sys=sy, frac=fr, **tcell(t / tc, al, {"all": (d.te / tc, len(d.t) - len(t))}, 500000 + 1000 * b.SYS.index(sy) + int(100 * fr) + len(al)))


def timeS(a):
    c, j = a; x, al = newdata(c, j); t = x[x <= .8]; return dict(sc=c, j=j, **tcell(t / .8, al, {"all": (2.5, int(((x > .8) & (x <= 2)).sum()))}, 600000 + 1000 * int(c[1]) + j, len(x) - len(t)))


JOBS = {"real": (real_job, [(y, f) for f in (.7, .5, .3) for y in b.SYS[::-1]]), "synth": (synth_job, [(c, j) for c in ("S1", "S2", "S3") for j in range(200)]),
        "timeR": (timeR, [(y, f, al) for y in b.SYS for f in (.3, .5, .7) for al in ([1, 2, 4], [1, 2, 4, 8])]), "timeS": (timeS, [(c, j) for c in NEW for j in range(100)])}
if __name__ == "__main__":
    k = sys.argv[1]; fn, J = JOBS[k]; b.drive(fn, J, f"results/her_robust_{k}.jsonl", int(sys.argv[2]) if k in ("real", "synth") else 1)
