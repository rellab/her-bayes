"""EM・MAP・ブートストラップ・VB・MCMC・格子の予測比較 (EXPERIMENT_PLAN_her_between.md)。
実行: <python> her_between.py smoke | real | synth   (並列。結果は results/her_between_{real,synth}.jsonl)"""
import json, math, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy import special, stats
import her_fast as f, her_split as H
from her_between_timing import cut
import srm_bayes as s

SHAPES = [[1], [2], [3], [4], [5], [1, 1], [1, 2], [1, 3], [1, 4], [2, 2], [2, 3], [1, 1, 1], [1, 1, 2], [1, 1, 3], [1, 2, 2]]
FIX = ([1, 2], [1, 4]); NS = 20000; B = 200


def prior(K, te, al, c=1.0):
    m = len(al); return ([c] * m, c * m / (2 * K), [2.0 * c] * m, [2.0 * c * te / x for x in al])


# ---------------------------------------------------------------- EM (SQUAREM つき、問題をまとめて解く)
def em(T, mask, te, al, pr, x0, maxit, tol=1e-9):
    """T, mask: (C,K)。x0: (C,2m) = log(omega_k), log(beta_k)。pr=None なら最尤。返り値 x, 目的関数, 反復数, 未収束。"""
    al = np.asarray(al, float); m = len(al); K = mask.sum(1).astype(float)
    if pr is None: a = np.ones(m); b = 0.0; mb = np.ones(m); pb = np.zeros(m)
    else: a, b, mb, pb = (np.asarray(v, float) for v in pr)
    lt = np.log(np.where(mask, T, 1.0)); Tm = T * mask; lo = -25.0

    def scale(x, sel):                                                       # 合計の尺度は閉じた形で最適化
        w = np.exp(x[:, :m]); F = special.gammainc(al, np.exp(x[:, m:]) * te)
        sc = ((a - 1).sum() + K[sel]) / np.maximum((w * (F + b)).sum(1), 1e-300)
        x = x.copy(); x[:, :m] += np.log(sc)[:, None]; return x

    def comp(x, sel):
        be = np.exp(x[:, m:])
        l = (x[:, :m] + al * x[:, m:] - special.gammaln(al))[:, None] + (al - 1) * lt[sel][:, :, None] - be[:, None] * Tm[sel][:, :, None]
        M = l.max(2); P = np.exp(l - M[:, :, None]); W = P.sum(2)
        return P, W, M, be

    def obj(x, sel):
        P, W, M, be = comp(x, sel); w = np.exp(x[:, :m])
        return (((M + np.log(W)) * mask[sel]).sum(1) - (w * special.gammainc(al, be * te)).sum(1)
                + ((a - 1) * x[:, :m] - b * w + (mb - 1) * x[:, m:] - pb * be).sum(1))

    def step(x, sel):
        P, W, M, be = comp(x, sel); r = P / W[:, :, None] * mask[sel][:, :, None]; w = np.exp(x[:, :m])
        s0, s1 = special.gammaincc(al, be * te), special.gammaincc(al + 1, be * te)
        n = r.sum(1) + w * s0; S = (r * T[sel][:, :, None]).sum(1) + w * al / be * s1
        w2 = (a - 1 + n) / (b + 1); b2 = (mb - 1 + al * n) / (pb + np.maximum(S, 1e-300))
        x2 = np.concatenate([np.log(np.maximum(w2, 1e-300)), np.log(np.maximum(b2, 1e-300))], 1)
        x2[:, :m] = np.maximum(x2[:, :m], lo)
        dead = x2[:, :m] <= lo; x2[:, m:] = np.where(dead, x[:, m:], x2[:, m:])
        return scale(x2, sel)

    x = scale(x0, np.arange(len(x0))); act = np.arange(len(x)); o = obj(x, act); its = 0; small = np.zeros(len(x), int)
    for its in range(1, maxit + 1):
        x_ = x[act]; x1 = step(x_, act); x2 = step(x1, act); r = x1 - x_; v = x2 - 2 * x1 + x_
        st = np.minimum(-np.sqrt((r ** 2).sum(1) / np.maximum((v ** 2).sum(1), 1e-300)), -1.0)[:, None]
        xn = x_ - 2 * st * r + st ** 2 * v
        bad = (np.abs(xn - x_).max(1) > 5) | ~np.isfinite(xn).all(1); xn[bad] = x2[bad]
        xn[:, :m] = np.maximum(xn[:, :m], lo)
        xn = step(xn, act); on, o2 = obj(xn, act), obj(x2, act)
        w = ~(on >= o2); xn[w] = x2[w]; on[w] = o2[w]
        d = on - o[act]; x[act] = xn; o[act] = on
        small[act] = np.where(d < tol * (1 + np.abs(on)), small[act] + 1, 0)
        act = act[small[act] < 3]
        if len(act) == 0: break
    return x, o, its, len(act)


def starts(t, te, al, n, rng):
    m = len(al); K = len(t); al = np.asarray(al, float)
    sd = np.where(np.arange(n) % 2 == 0, 1.5, 0.8)[:, None]                # 半分は広く散らす (数件だけに張りつく成分にも届くように)
    mean = np.exp(np.log(t.mean()) + sd * rng.normal(size=(n, m)))
    if m > 1: mean[0] = t.mean() * np.linspace(0.6, 1.6, m)
    else: mean[0] = t.mean()
    return np.concatenate([np.log(K * 1.3 * rng.dirichlet(np.full(m, 2.0), n) + 1e-6), np.log(al / mean)], 1)


def fit(t, te, al, pr, rng, n=20, maxit=2000):
    T = np.tile(t, (n, 1)); x, o, its, nc = em(T, np.ones_like(T, bool), te, al, pr, starts(t, te, al, n, rng), maxit)
    i = int(np.argmax(o)); m = len(al)
    return np.exp(x[i, :m])[None], np.exp(x[i, m:])[None], float(o[i]), dict(iters=its, nc=nc)


def boot(t, te, al, w, be, rng):
    al = np.asarray(al, float); m = len(al); K = len(t); F = special.gammainc(al, be[0] * te); mu = w[0] * F; ds, redraw = [], 0
    while len(ds) < B:
        k = rng.poisson(mu.sum())
        if k <= 1: redraw += 1; continue
        z = rng.choice(m, k, p=mu / mu.sum())
        ds.append(np.sort(np.clip(special.gammaincinv(al[z], np.maximum(rng.random(k) * F[z], 1e-300)) / be[0][z], te * 1e-9, te)))
    L = max(map(len, ds)); T = np.zeros((3 * B, L)); mk = np.zeros((3 * B, L), bool); x0 = np.empty((3 * B, 2 * m))
    for j, d in enumerate(ds):
        for q in range(3): T[3 * j + q, :len(d)] = d; mk[3 * j + q, :len(d)] = True
        x0[3 * j] = np.concatenate([np.maximum(np.log(w[0]), -10), np.log(be[0])]); x0[3 * j + 1:3 * j + 3] = starts(d, te, al, 3, rng)[1:]
    x, o, its, nc = em(T, mk, te, al, None, x0, 500)
    i = np.argmax(np.where(np.isfinite(o), o, -np.inf).reshape(B, 3), 1) + 3 * np.arange(B)
    return np.exp(x[i, :m]), np.exp(x[i, m:]), dict(redraw=redraw, nc=nc)


# ---------------------------------------------------------------- 事後分布の標本 (omega_k, beta_k, R)
def samp_i(q, K, al, pr, rng):
    a, b, mb, pb = (np.asarray(v, float) for v in pr); m = len(al)
    R = rng.choice(len(q["p"]), NS, p=q["p"] / q["p"].sum()); x = np.exp(q["lx"](f.xr(R)))
    w = rng.gamma(a.sum() + K + R, 1 / (b + 1)); g = rng.gamma(a + x[:, :m])
    return w[:, None] * g / g.sum(1, keepdims=True), rng.gamma(mb + np.asarray(al) * x[:, :m]) / (pb + x[:, m:]), R


def samp_iii(q, K, al, pr, rng):
    a, b, mb, pb = (np.asarray(v, float) for v in pr); W, Be, Rs = [], [], 0
    for k, c in enumerate(q["comp"]):
        R = rng.choice(len(c["qR"]), NS, p=c["qR"] / c["qR"].sum()); Nk = c["Kk"] + R
        bb = np.exp(np.interp(f.xr(R), f.xr(q["nd"]), np.log(c["bb"])))
        W.append(rng.gamma(a[k] + Nk, 1 / (b + 1))); Be.append(rng.gamma(mb[k] + al[k] * Nk) / bb); Rs = Rs + R
    return np.stack(W, 1), np.stack(Be, 1), Rs


def samp_ii(q, K, al, pr, rng):
    a, b, mb, pb = (np.asarray(v, float) for v in pr); al = np.asarray(al, float)
    R = np.sort(rng.choice(len(q["p"]), NS, p=q["p"] / q["p"].sum())); N1 = np.empty(NS)
    for r in np.unique(R):
        i = R == r; n = np.arange(K + r + 1.0); n2 = K + r - n
        L = q["sp"](f.xr(r), n / (K + r))[0] + special.gammaln(a[0] + n) + special.gammaln(a[1] + n2) - special.gammaln(n + 1) - special.gammaln(n2 + 1)
        p = np.exp(L - L.max()); N1[i] = rng.choice(len(n), i.sum(), p=p / p.sum())
    N = np.stack([N1, K + R - N1], 1); ab = mb + al * N; X = np.stack([f.xr(R), N1 / (K + R)], 1)
    from scipy.interpolate import RegularGridInterpolator
    lb = RegularGridInterpolator((f.xr(q["nd"]), q["sg"]), q["BB"])(X)
    return rng.gamma(a + N, 1 / (b + 1)), rng.gamma(ab) / (np.exp(lb) * ab), R


def from_x(x, t, te, al, pr, rng):
    """omega を消した母数 x から omega と R を引く。"""
    a, b, mb, pb = (np.asarray(v, float) for v in pr); m = len(al); al = np.asarray(al, float)
    v, be = x[:, :m - 1], np.exp(x[:, m - 1:])
    p = np.exp(np.concatenate([np.zeros((len(x), 1)), np.cumsum(special.log_expit(-v), 1)], 1) + np.concatenate([special.log_expit(v), np.zeros((len(x), 1))], 1))
    w = rng.gamma(a.sum() + len(t), 1 / (b + (p * special.gammainc(al, be * te)).sum(1)))
    wk = w[:, None] * p; return wk, be, rng.poisson((wk * special.gammaincc(al, be * te)).sum(1))


def exact(t, te, al, pr, rng, mc=None):
    """格子の事後分布と log 周辺尤度。1・2 成分は 2 段階で範囲を決め、3 成分は並列 MCMC の標本の範囲を使う。"""
    al_ = np.asarray(al, float); P = tuple(np.asarray(v, float) for v in pr); a, b, mb, pb = P; m = len(al); K = len(t)
    const = (a.sum() * np.log(b) - special.gammaln(a.sum()) + special.gammaln(a.sum() + K) + (mb * np.log(pb) - special.gammaln(mb)).sum()
             + special.gammaln(a.sum()) - special.gammaln(a).sum())
    G = lambda y, k: np.exp(H.logg(t[None], al_[k], np.exp(y)[:, None]))
    pry = lambda y, k: mb[k] * y - pb[k] * np.exp(y)

    def lp(ax):
        ys = ax[m - 1:]; g = [G(y, k) for k, y in enumerate(ys)]; F = [special.gammainc(al_[k], np.exp(y) * te) for k, y in enumerate(ys)]
        if m == 1:
            return np.log(np.maximum(g[0], 1e-300)).sum(1) + pry(ys[0], 0) - (a.sum() + K) * np.log(b + F[0])
        out = np.empty([len(x) for x in ax], dtype=np.float32 if m == 3 else float)
        for i, v1 in enumerate(ax[0]):
            p1 = special.expit(v1); l1, l1c = special.log_expit(v1), special.log_expit(-v1)
            for j, v2 in enumerate(ax[1] if m == 3 else [0.0]):
                p = [p1, 1 - p1] if m == 2 else [p1, (1 - p1) * special.expit(v2), (1 - p1) * special.expit(-v2)]
                sh = lambda x, k: x.reshape([-1 if q == k else 1 for q in range(m)])
                ll = 0.0
                for c in range(0, K, 8):
                    q = 1.0
                    for n in range(c, min(c + 8, K)):
                        sc = max(gg[:, n].max() for gg in g); q = q * (sum(p[k] * sh(g[k][:, n], k) for k in range(m)) / sc); ll = ll + np.log(sc)
                    ll = ll + np.log(np.maximum(q, 1e-300))
                mF = sum(p[k] * sh(F[k], k) for k in range(m))
                L = ll + sum(sh(pry(ys[k], k), k) for k in range(m)) - (a.sum() + K) * np.log(b + mF) + a[0] * l1 + a[1:].sum() * l1c
                if m == 3: out[i, j] = L + a[1] * special.log_expit(v2) + a[2] * special.log_expit(-v2)
                else: out[i] = L
        return out
    c = np.log(al_ / te)
    if m == 3:
        x = np.concatenate(mc["x"]); lo, hi = x.min(0), x.max(0); wd = 0.1 * (hi - lo)
        ax = [np.linspace(l - d, h_ + d, 24 if k < 2 else 30) for k, (l, h_, d) in enumerate(zip(lo, hi, wd))]
    else:
        fine = (400,) if m == 1 else (60, 120, 120)
        ax = [np.linspace(-14, 14, 41)] * (m - 1) + [np.linspace(c[k] - 12, c[k] + 10, 89) for k in range(m)]
        for _ in range(2):
            L = lp(ax); keep = L > L.max() - 30; new = []
            for j in range(len(ax)):
                w = np.where(keep.any(axis=tuple(q for q in range(len(ax)) if q != j)))[0]
                new.append(np.linspace(ax[j][max(w[0] - 1, 0)], ax[j][min(w[-1] + 1, len(ax[j]) - 1)], fine[j]))
            ax = new
    L = lp(ax).astype(float); M = L.max(); p = np.exp(L - M).ravel(); tot = p.sum()
    lz = M + np.log(tot) + sum(np.log(x[1] - x[0]) for x in ax) + const
    i = np.unravel_index(np.minimum(np.searchsorted(np.cumsum(p) / tot, rng.random(NS)), len(p) - 1), L.shape)
    return from_x(np.stack([x[k] for x, k in zip(ax, i)], 1), t, te, al, pr, rng), float(lz)


def demc_short(t, te, al, pr, sec, seed):
    """VB と同じ時間で打ち切る (段数を時間から決める)。"""
    t0 = time.perf_counter(); f.demc(t, te, al, pr, seed=seed + 7, n0=20, nmax=20); per = (time.perf_counter() - t0) / 20
    n = max(int(sec / per), 4); t0 = time.perf_counter(); q = f.demc(t, te, al, pr, seed=seed, n0=n, nmax=n)
    return q, n, time.perf_counter() - t0


# ---------------------------------------------------------------- 採点
def score(w, be, al, tc, win, rng, R=None, ytrue=None, Rtrue=None):
    """win: [(終わり, 実際の故障数)]。"""
    al = np.asarray(al, float); F0 = special.gammaincc(al, be * tc); out = {}
    rep = max(1, NS // len(w))
    for name, (end, y) in win.items():
        mu = (w * np.maximum(F0 - special.gammaincc(al, be * end), 0)).sum(1); mu = np.maximum(mu, 1e-12)
        ls = special.logsumexp(y * np.log(mu) - mu - special.gammaln(y + 1)) - np.log(len(mu))
        d = rng.poisson(np.minimum(np.repeat(mu, rep), 1e12)); l, u = np.quantile(d, [.05, .95], method="inverted_cdf")
        out[name] = dict(ls=float(ls), lo=float(l), hi=float(u), cov=int(l <= y <= u), iscore=float(u - l + 20 * max(l - y, 0) + 20 * max(y - u, 0)), mean=float(mu.mean()))
    if R is None: R = rng.poisson(np.minimum(np.repeat((w * F0).sum(1), rep), 1e12))
    q = np.quantile(R, [.005, .05, .5, .95, .995], method="inverted_cdf"); out["resid"] = dict(mean=float(np.mean(R)), sd=float(np.std(R)), q=[float(v) for v in q])
    if Rtrue is not None: out["resid"]["cov"] = int(q[1] <= Rtrue <= q[3])
    for u in (0.05, 1.0):
        r = np.exp(-(w * np.maximum(F0 - special.gammaincc(al, be * tc * (1 + u)), 0)).sum(1)); out[f"R{u}"] = [float(r.mean()), *map(float, np.quantile(r, [.005, .995]))]
    return out


def mult(al): return sum(math.lgamma(al.count(v) + 1) for v in set(al))


def cell(t, tc, win, fixed, cprior, seed, sel_exact=True, Rtrue=None, do_ml=True, do_ii=True):
    K = len(t); ss = np.random.SeedSequence(seed); rng = np.random.default_rng(ss); out = {"K": K, "fix": {}, "sel": {}, "err": []}
    sc = lambda w, be, al, R=None: score(w, be, al, tc, win, rng, R, Rtrue=Rtrue)
    def run(fn, *a, **k):
        t0 = time.perf_counter(); q = fn(*a, **k); return q, time.perf_counter() - t0
    def guard(name, fn):
        try: return fn()
        except Exception as e: out["err"].append(f"{name}: {type(e).__name__} {e}"[:200]); return None
    def ml_info(w, o): p = w[0] / w[0].sum(); return dict(obj=o, omega=float(w.sum()), div=int(w.sum() > 10 * K), degen=int(p.min() < .01) if len(p) > 1 else 0)
    if True:
        ML = {}
        for al in (SHAPES if do_ml else []):
            (w, be, o, i), T = run(fit, t, tc, al, None, rng); ML[str(al)] = (w, be, o, T, i)
    for al in fixed:
        pr = prior(K, tc, al, cprior); r = {}
        if do_ml:
            w, be, o, T, i = ML[str(al)]; r["ml"] = dict(sc(w, be, al), time=T, **i, **ml_info(w, o))
            def pb():
                (w2, b2, i2), T2 = run(boot, t, tc, al, w, be, rng); r["pb"] = dict(sc(w2, b2, al), time=T + T2, **i2)
            guard("pb", pb)
        (w, be, o, i), T = run(fit, t, tc, al, pr, rng); r["map"] = dict(sc(w, be, al), time=T, **i, **ml_info(w, o))
        q, Ti = run(f.vb_n_fast, t, tc, al, pr); r["i"] = dict(sc(*_a(samp_i(q, K, al, pr, rng), al)), time=Ti, bound=q["bound"], nc=q["notconv"])
        q, T = run(f.vb_indep_fast, t, tc, al, pr); r["iii"] = dict(sc(*_a(samp_iii(q, K, al, pr, rng), al)), time=T, bound=q["bound"], nc=q["notconv"])
        if K <= 150 and do_ii:
            def ii():
                q, T = run(f.vb_pair_nodes, t, tc, al, pr); r["ii"] = dict(sc(*_a(samp_ii(q, K, al, pr, rng), al)), time=T, bound=q["bound"], nc=q["notconv"])
            guard("ii", ii)
        def mc():
            q, T = run(f.demc, t, tc, al, pr, seed=seed + 1, n0=250, nmax=64000); X = q["x"].reshape(-1, q["x"].shape[2])
            X = X[rng.choice(len(X), NS)]; r["mcmc"] = dict(sc(*_a(from_x(X, t, tc, al, pr, rng), al)), time=T, rhat=q["rhat"], ess=q["ess"], nc=q["notconv"])
            q, n, T = demc_short(t, tc, al, pr, Ti, seed + 2); X = q["x"].reshape(-1, q["x"].shape[2])
            X = X[rng.choice(len(X), NS)]; r["mcmc_short"] = dict(sc(*_a(from_x(X, t, tc, al, pr, rng), al)), time=T, steps=n)
        guard("mcmc", mc)
        def gr():
            (S, lz), T = run(exact, t, tc, al, pr, rng); r["grid"] = dict(sc(*_a(S, al)), time=T, logz=lz)
        guard("grid", gr)
        out["fix"][str(al)] = r
    # 形状の選択
    crit = {k: {} for k in ("aic", "bic", "i", "iii", "grid")}; Q = {}; TT = dict.fromkeys(("ml", "i", "iii", "grid"), 0.0)
    for al in SHAPES:
        pr = prior(K, tc, al, cprior); k = str(al)
        if do_ml: crit["aic"][k] = ML[k][2] - 2 * len(al); crit["bic"][k] = ML[k][2] - len(al) * math.log(K); TT["ml"] += ML[k][3]
        q, T = run(f.vb_n_fast, t, tc, al, pr); TT["i"] += T; crit["i"][k] = q["bound"]; Q["i", k] = q
        q, T = run(f.vb_indep_fast, t, tc, al, pr); TT["iii"] += T; crit["iii"][k] = q["bound"]; Q["iii", k] = q
        if sel_exact:
            def ex():
                t0 = time.perf_counter(); mc_ = f.demc(t, tc, al, pr, seed=seed + 3, n0=250, nmax=64000) if len(al) == 3 else None
                S, lz = exact(t, tc, al, pr, rng, mc_); TT["grid"] += time.perf_counter() - t0; crit["grid"][k] = lz; Q["grid", k] = S
            guard("grid" + k, ex)
    out["crit"] = {k: v for k, v in crit.items() if v}
    for name, src in (("aic", "aic"), ("bic", "bic"), ("i", "i"), ("iii", "iii"), ("grid", "grid"), ("i_adj", "i"), ("iii_adj", "iii")):
        c = crit[src]
        if not c: continue
        k = max(c, key=lambda z: c[z] + (mult(json.loads(z)) if name.endswith("_adj") else 0)); al = json.loads(k); pr = prior(K, tc, al, cprior)
        if src in ("aic", "bic"): w, be = ML[k][:2]; v = sc(w, be, al)
        elif src == "i": v = sc(*_a(samp_i(Q["i", k], K, al, pr, rng), al))
        elif src == "iii": v = sc(*_a(samp_iii(Q["iii", k], K, al, pr, rng), al))
        else: v = sc(*_a(Q["grid", k], al))
        out["sel"][name] = dict(v, shape=al, time=TT["ml" if src in ("aic", "bic") else src])
        if name == "aic":
            def pb2():
                (w2, b2, i2), T2 = run(boot, t, tc, al, w, be, rng); out["sel"]["aic_pb"] = dict(sc(w2, b2, al), shape=al, time=TT["ml"] + T2, **i2)
            guard("aic_pb", pb2)
    return out


def _a(S, al): return S[0], S[1], al, S[2]


# ---------------------------------------------------------------- データ
SYS = ["ss1a", "ss1b", "ss1c", "ss2", "ss3", "ss4", "sys1", "sys14c", "sys17", "sys2", "sys27", "sys3", "sys4", "sys40", "sys5", "sys6"]


def real_job(a):
    sy, fr, c = a; t0 = time.time(); d = s.Data.read(f"data/musa/{sy}.csv"); t, tc = cut(sy, fr); K = len(t)
    win = {"all": (d.te, len(d.t) - K)}; e = tc + 0.25 * (d.te - tc); win["q25"] = (e, int((d.t[K:] <= e).sum()))
    r = cell(t / tc, 1.0, {k: (v[0] / tc, v[1]) for k, v in win.items()}, FIX, c, 1000 * SYS.index(sy) + int(100 * fr) + int(c))
    return dict(sys=sy, frac=fr, c=c, y={k: v[1] for k, v in win.items()}, wall=time.time() - t0, **r)


def simulate(sc, rng):
    while True:
        n = rng.poisson(60)
        if sc == "S3": x = 0.7 * np.exp(0.8 * rng.normal(size=n))
        else:
            z = rng.random(n) < (0.5 if sc == "S1" else 0.4); a2 = 2 if sc == "S1" else 4
            x = np.where(z, rng.gamma(1, 0.3, n), rng.gamma(a2, 1.0 / a2, n))
        x = np.sort(x)
        if (x <= 0.8).sum() >= 5: return x


def synth_job(a, base=50000):
    sc, j = a; seed = base + 1000 * int(sc[1]) + j; x = simulate(sc, np.random.default_rng(seed)); t = x[x <= .8]; t0 = time.time()
    y = int(((x > .8) & (x <= 2)).sum())
    r = cell(t / .8, 1.0, {"all": (2.5, y)}, ([1, 4],) if sc == "S2" else ([1, 2],), 1.0, seed, sel_exact=False, Rtrue=len(x) - len(t))
    return dict(sc=sc, j=j, y=y, Rtrue=len(x) - len(t), wall=time.time() - t0, **r)


def drive(fn, jobs, path, nw):
    if os.path.exists(path): sys.exit(f"{path} がすでにある")
    with ProcessPoolExecutor(nw) as ex, open(path, "w") as out:
        fu = {ex.submit(fn, j): j for j in jobs}
        for n, x in enumerate(as_completed(fu), 1):
            try: line = json.dumps(x.result())
            except Exception as e: line = json.dumps(dict(job=fu[x], fail=f"{type(e).__name__}: {e}"))
            out.write(line + "\n"); out.flush(); print(n, len(jobs), fu[x], line[-60:] if "fail" in line else "", flush=True)


if __name__ == "__main__":
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    if sys.argv[1] == "real": drive(real_job, [(y, fr, c) for y in SYS[::-1] for fr in (.7, .5, .3) for c in (1.0, 5.0)], "results/her_between_real.jsonl", nw)
    elif sys.argv[1] == "synth": drive(synth_job, [(sc, j) for sc in ("S1", "S2", "S3") for j in range(200)], "results/her_between_synth.jsonl", nw)
