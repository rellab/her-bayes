"""omega に情報を入れない事前分布の Hyper-Erlang ベイズ推定 (EXPERIMENT_PLAN_her_robust.md)。
合計 S = sum omega_k: p(S) ∝ 1/S (定数 1)、pi ~ Dir(1,...,1)、beta_k ~ Gamma(mb_k, pb_k)。故障数は事前分布に使わない。
更新式は a=(1,..,1), b=1 の her_fast と同じで、N = K+R ごとの重みだけが変わる。"""
import numpy as np
from scipy import special
from scipy.interpolate import PchipInterpolator, make_interp_spline
import her_bayes as h, her_fast as f, her_split as H

NEX = 2000                                   # ここまでの R は整数で和をとり、先は log R の積分


def bprior(al, te=1.0, shape=2.0, scale=1.0):
    """beta_k ~ Gamma(shape, shape*scale*te/alpha_k)。平均は alpha_k/(scale*te)。"""
    return [float(shape)] * len(al), [shape * scale * te / x for x in al]


def lgr(K, R):
    """log Gamma(K+R) - log R!。大きい R で桁落ちしない形。"""
    R = np.asarray(R, float); i = np.arange(1.0, K)
    return np.array([np.log(r + i).sum() for r in np.atleast_1d(R)]).reshape(R.shape) if K > 1 else np.zeros(R.shape)


def quad(rmax, n=4000):
    """R の求積点と log 重み。"""
    if rmax <= NEX: return np.arange(rmax + 1.0), np.zeros(int(rmax) + 1)
    u = np.linspace(np.log(NEX + .5), np.log(rmax), n); w = np.full(n, u[1] - u[0]); w[[0, -1]] /= 2
    return np.concatenate([np.arange(NEX + 1.0), np.exp(u)]), np.concatenate([np.zeros(NEX + 1), np.log(w) + u])


def vb_n(t, te, alpha, bp, ratio=1.25, tol=1e-9, maxit=5000, cap=1e8, tail=1e-5, trace=None):
    mb, pb = (np.asarray(v, float) for v in bp); al = np.asarray(alpha, float); K, m = len(t), len(al); a = np.ones(m)
    lt = np.log(t)[:, None]; cst = (al - 1) * lt - special.gammaln(al)

    def step(x, r):
        n, sj = x[:m], x[m:]; c, ab, bb = a + n, mb + al * n, pb + sj; xi = ab / bb
        lw = special.digamma(c) - special.digamma(c.sum()) + al * (special.digamma(ab) - np.log(ab))
        lo = lw + al * np.log(xi) + cst - xi * t[:, None]
        M = lo.max(1); P = np.exp(lo - M[:, None]); W = P.sum(1); P /= W[:, None]
        sf0 = special.gammaincc(al, xi * te); u = np.exp(lw) * sf0; U = u.sum()
        n2 = P.sum(0) + r * u / U
        s2 = P.T @ t + r * u / U * al / xi * special.gammaincc(al + 1, xi * te) / np.maximum(sf0, 1e-300)
        return np.concatenate([n2, s2]), (M + np.log(W)).sum(), U

    x = np.concatenate([np.full(m, K / m), np.full(m, t.sum() / m)])
    if len(set(al)) < m:
        g = np.array_split(np.sort(t), m); x = np.array([max(len(v), 1) for v in g] + [v.sum() if len(v) else t.mean() for v in g], float)
    nodes, sol, fv, nc, its, best, R = [], [], [], 0, 0, -np.inf, 0
    while True:
        if len(nodes) > 10:                                                 # 直前 2 点から外挿して初期値にする
            e = np.log((K + R) / (K + nodes[-1])) / np.log((K + nodes[-1]) / (K + nodes[-2])); x = sol[-1] * (sol[-1] / sol[-2]) ** e
        elif nodes: x = x * (K + R) / (K + nodes[-1])
        x, it, ok = f.squarem(lambda y: step(y, R)[0], x, tol, maxit); nc += not ok; its = max(its, it)
        if trace is not None: trace.append((R, it, ok))
        _, sW, U = step(x, R); c, ab, bb = a + x[:m], mb + al * x[:m], pb + x[m:]
        rem = sW + R * np.log(U) - h._kl_dir(c, a) - h._kl_gamma(ab, bb, mb, pb).sum() + float(lgr(K, float(R)))
        nodes.append(R); sol.append(x.copy()); fv.append(rem); best = max(best, rem + np.log(R + 1.0))
        if (R > 60 and rem + np.log(R) < best + np.log(tail)) or R >= cap: break
        R = R + 1 if R < 8 else max(R + 1, int(round(R * ratio)))
    nd = np.array(nodes, float); Rq, lwq = quad(nd[-1]); L = make_interp_spline(f.xr(nd), np.array(fv), k=3)(f.xr(Rq)) + lwq
    bound = special.logsumexp(L)
    return dict(R=Rq, p=np.exp(L - bound), bound=float(bound), nodes=len(nd), Rmax=float(nd[-1]), last=float(np.exp(fv[-1] + np.log(nd[-1]) - bound)),
                notconv=nc, iters=its, lx=make_interp_spline(f.xr(nd), np.log(np.array(sol)), k=3))


def vb_indep(t, te, alpha, bp, tol=1e-8, maxit=100):
    """成分ごと独立 ＋ q(u)。u の期待値 b で her_fast.vb_indep_fast を解き、b = m / sum E[omega_k] の不動点を求める。"""
    m = len(alpha); K = len(t); S = 2.0 * K; hist = []
    for it in range(1, maxit + 1):
        b = m / S; q = f.vb_indep_fast(t, te, alpha, ([1.0] * m, b, *bp))
        S2 = sum((1 + c["Kk"] + c["qR"] @ np.arange(len(c["qR"]))) for c in q["comp"]) / (b + 1); hist.append((np.log(S), np.log(S2)))
        if abs(hist[-1][1] - hist[-1][0]) < tol: break
        z = hist[-1][1]
        if len(hist) > 1:                                                   # 割線法
            (x0, y0), (x1, y1) = hist[-2:]; d = (y1 - x1) - (y0 - x0)
            if d != 0: z2 = x1 - (y1 - x1) * (x1 - x0) / d; z = z2 if abs(z2 - x1) < 2 else z
        S = float(np.exp(z))
    q["b"] = b; q["outer"] = it; q["notconv"] = int(q["notconv"] or it == maxit)
    q["bound"] += m - m * np.log(m) + special.gammaln(m); return q


# ---------------------------------------------------------------- 並列 MCMC (S と割り当てを消した事後分布)
def logpost(x, t, te, al, bp):
    """x = (折れ棒の logit (m-1), log beta (m))。log 密度 (x の尺度、正規化前) と F = sum pi_k G(te; k)、1-F。"""
    mb, pb = bp; m = len(al); K = len(t); C = len(x); v, y = x[:, :m - 1], x[:, m - 1:]; be = np.exp(y)
    lv, l1 = special.log_expit(v), special.log_expit(-v)
    lp = np.concatenate([np.zeros((C, 1)), np.cumsum(l1, 1)], 1) + np.concatenate([lv, np.zeros((C, 1))], 1)
    pr = (lv + np.arange(m - 1, 0, -1) * l1).sum(1) + (mb * y - pb * be).sum(1)     # Dir(1) と折れ棒のヤコビアン
    G = np.exp(lp + al * y - special.gammaln(al))[:, None, :] * np.exp((al - 1) * np.log(t)[:, None] - be[:, None, :] * t[:, None])
    p = np.exp(lp); Fc = (p * special.gammainc(al, be * te)).sum(1); S = (p * special.gammaincc(al, be * te)).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        L = np.log(G.sum(2)).sum(1) + pr - K * np.log(Fc)
    return np.where(np.isfinite(L), L, -np.inf), Fc, S


def demc(t, te, alpha, bp, C=100, seed=1, n0=250, ess=2000, rhat=1.01, nmax=64000, deadline=None):
    """her_fast.demc と同じ更新。deadline (perf_counter の時刻) を与えると、R-hat に関係なく時計で打ち切る。監視量は log(1/F - 1)。"""
    bp = tuple(np.asarray(v, float) for v in bp); al = np.asarray(alpha, float); m = len(al); d = 2 * m - 1; rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(0, 1.5, (C, m - 1)), np.log(al / te) + rng.normal(0, 1, (C, m))], 1)
    L, Fc, S = logpost(x, t, te, al, bp); e = np.log(S + 1e-300) - np.log(Fc)
    hf = C // 2; idx = [np.arange(hf), np.arange(hf, C)]; Z, X, n = [], [], 0; g0 = 2.38 / np.sqrt(2 * d); target = nmax if deadline else n0
    import time
    while True:
        while n < target and not (deadline and n >= 4 and time.perf_counter() > deadline):
            for g in (0, 1):
                me, ot = idx[g], idx[1 - g]; i = rng.integers(0, hf, hf); j = (i + rng.integers(1, hf, hf)) % hf
                gam = 1.0 if n % 10 == 9 else g0 * np.exp(rng.normal(0, 0.3, (hf, 1)))
                y = x[me] + gam * (x[ot[i]] - x[ot[j]]) + rng.normal(0, 1e-3, (hf, d)); Ly, Fy, Sy = logpost(y, t, te, al, bp)
                ok = np.log(rng.random(hf)) < Ly - L[me]
                x[me[ok]], L[me[ok]], e[me[ok]] = y[ok], Ly[ok], (np.log(Sy + 1e-300) - np.log(np.maximum(Fy, 1e-300)))[ok]
            Z.append(e.copy()); X.append(x.copy()); n += 1
        tl = time.perf_counter()
        z = np.array(Z[n // 2:]); Rh, es = f.ess_rhat(z) if len(z) >= 4 else (np.inf, 0.0); good = Rh <= rhat and es >= ess
        if good or deadline or n >= nmax: return dict(z=z, x=np.array(X[n // 2:]), rhat=Rh, ess=es, steps=n, tloop=tl, notconv=int(not good))
        target = 2 * n


# ---------------------------------------------------------------- 数値積分 (1〜3 成分)
def grid(t, te, alpha, bp, mc=None, n=None, ns=20000, rng=None):
    """log 周辺尤度 (p(S)=1/S の定数 1 のもとで。形状の間で比べられる) と、x の標本。3 成分の範囲は MCMC の標本から。"""
    mb, pb = (np.asarray(v, float) for v in bp); al = np.asarray(alpha, float); m = len(al); K = len(t); lt = np.log(t)
    def lp(ax):
        ys = ax[m - 1:]; sh = lambda v, k: v.reshape([-1 if q == k else 1 for q in range(m)])
        g = [np.exp(al[k] * y[:, None] + (al[k] - 1) * lt - np.exp(y)[:, None] * t - special.gammaln(al[k])) for k, y in enumerate(ys)]
        sc = np.max([v.max(0) for v in g], 0); g = [v / sc for v in g]; F_ = [special.gammainc(al[k], np.exp(y) * te) for k, y in enumerate(ys)]
        pri = sum(sh(mb[k] * y - pb[k] * np.exp(y), k) for k, y in enumerate(ys)); out = np.empty([len(v) for v in ax])
        for i in np.ndindex(*out.shape[:m - 1]):
            v = np.array([ax[q][i[q]] for q in range(m - 1)]); l1 = special.log_expit(-v); lv = special.log_expit(v)
            p = np.exp(np.concatenate([[0], np.cumsum(l1)]) + np.concatenate([lv, [0]])); ll = 0.0; q = 1.0
            for j in range(K):
                q = q * sum(p[k] * sh(g[k][:, j], k) for k in range(m))
                if j % 6 == 5 or j == K - 1: ll = ll + np.log(np.maximum(q, 1e-300)); q = 1.0
            out[i] = ll + pri - K * np.log(sum(p[k] * sh(F_[k], k) for k in range(m))) + (lv + np.arange(m - 1, 0, -1) * l1).sum()
        return out + np.log(sc).sum()
    c = np.log(al / te)
    if m == 3:
        x = mc["x"].reshape(-1, 5); lo, hi = x.min(0), x.max(0); w = .1 * (hi - lo); n = n or (24, 24, 30, 30, 30)
        ax = [np.linspace(l - e, u + e, k) for l, u, e, k in zip(lo, hi, w, n)]
    else:
        n = n or ((600,) if m == 1 else (60, 120, 120)); ax = [np.linspace(-14, 14, 41)] * (m - 1) + [np.linspace(v - 18, v + 10, 113) for v in c]
        for _ in range(2):
            L = lp(ax); keep = L > L.max() - 25; new = []
            for j in range(len(ax)):
                w = np.where(keep.any(axis=tuple(q for q in range(len(ax)) if q != j)))[0]
                new.append(np.linspace(ax[j][max(w[0] - 1, 0)], ax[j][min(w[-1] + 1, len(ax[j]) - 1)], n[j]))
            ax = new
    L = lp(ax); M = L.max(); p = np.exp(L - M).ravel()
    lz = M + np.log(p.sum()) + sum(np.log(v[1] - v[0]) for v in ax) + special.gammaln(K) + special.gammaln(m) + (mb * np.log(pb) - special.gammaln(mb)).sum()
    out = dict(logz=float(lz), ax=ax, p=p.reshape(L.shape) / p.sum())
    if rng is not None:
        i = np.unravel_index(np.minimum(np.searchsorted(np.cumsum(p) / p.sum(), rng.random(ns)), len(p) - 1), L.shape)
        out["x"] = np.stack([v[k] + (rng.random(ns) - .5) * (v[1] - v[0]) for v, k in zip(ax, i)], 1)
    return out


def draws(x, t, te, al, bp, rng):
    """x から (omega_k, beta_k) と残存 R。S | x ~ Gamma(K, F)。"""
    al = np.asarray(al, float); m = len(al); v, be = x[:, :m - 1], np.exp(x[:, m - 1:]); o = np.zeros((len(x), 1))
    p = np.exp(np.concatenate([o, np.cumsum(special.log_expit(-v), 1)], 1) + np.concatenate([special.log_expit(v), o], 1))
    w = (rng.gamma(len(t), 1, len(x)) / (p * special.gammainc(al, be * te)).sum(1))[:, None] * p
    return w, be, rng.poisson(np.minimum((w * special.gammaincc(al, be * te)).sum(1), 1e15))


# ---------------------------------------------------------------- (N1,N2) 構造
def _n1pts(top, ns=400):
    """N1 = 0..top の求積点と log 重み。top が小さければ整数全部、大きければ両端から等比に置いた点の台形則。"""
    if top <= NEX: return np.arange(top + 1.0), np.zeros(int(top) + 1)
    g = np.geomspace(1, top / 2, ns); x = np.unique(np.concatenate([[0], g, top - g, [top]])); w = np.zeros(len(x)); dx = np.diff(x); w[:-1] += dx / 2; w[1:] += dx / 2
    w[[0, -1]] += .5; return x, np.log(w)


def zc(n1, top):
    """補間の座標。両端 (N1 が 0 や top の近く) を引き伸ばす。"""
    return np.log((n1 + 1.0) / (top - n1 + 1.0))


def vb_pair(t, te, alpha, bp, ratio=1.25, dz=0.25, tol=1e-9, maxit=3000, tail=1e-5, cap=1e8, trace=None):
    mb, pb = (np.asarray(v, float) for v in bp); al = np.asarray(alpha, float); K = len(t); o = np.ones(2); nodes, F, BB, V = [], [], [], []; nc = 0; prev = None; best = -np.inf; R = 0
    while True:
        top = K + R; Z = np.log(top + 1.0); u = np.linspace(-Z, Z, max(int(2 * Z / dz), 12)); N1 = np.unique(np.concatenate([[0, 1, 2, 3, top - 3, top - 2, top - 1, top], np.clip(np.round((top * np.exp(u) + np.exp(u) - 1) / (1 + np.exp(u))), 0, top)]))
        z = zc(N1, top); ab = mb + al * np.stack([N1, top - N1], 1)
        init = ab / (al * K / t.sum()) if prev is None else np.exp(np.stack([np.interp(z, prev[0], prev[1][:, k]) for k in (0, 1)], 1)) * ab
        d, n_, its = H._pair_solve(t, te, al, o, 1.0, mb, pb, N1, top - N1, init, tol, maxit); nc += n_; lb = np.log(d["bb"] / ab); prev = (z, lb)
        rem = d["L"] + special.gammaln(float(top)) - special.gammaln(2.0 + top) + (2 + top) * np.log(2)   # S の部分だけ差し替え (a=1, b=1 の版からの差)
        x, lw = _n1pts(top); sp = PchipInterpolator(z, rem); v = special.logsumexp(sp(zc(x, top)) + lw)
        if trace is not None: trace.append((R, its, n_, v, N1, rem, d["bb"]))
        nodes.append(R); F.append(sp); BB.append((z, lb)); V.append(v); best = max(best, v + np.log(R + 1.0))
        if (R > 60 and v + np.log(R) < best + np.log(tail)) or R >= cap: break
        R = R + 1 if R < 8 else max(R + 1, int(round(R * ratio)))
    nd = np.array(nodes, float); Rq, lwq = quad(nd[-1]); L = make_interp_spline(f.xr(nd), np.array(V), k=3)(f.xr(Rq)) + lwq; bd = special.logsumexp(L)
    return dict(R=Rq, p=np.exp(L - bd), bound=float(bd), notconv=nc, nd=nd, F=F, BB=BB, Rmax=float(nd[-1]), V=np.array(V))


# ---------------------------------------------------------------- 変分事後分布の標本 (omega_k, beta_k, R)
def _R(q, ns, rng): return np.sort(q["R"][rng.choice(len(q["R"]), ns, p=q["p"] / q["p"].sum())])


def samp_n(q, K, al, bp, ns, rng):
    al = np.asarray(al, float); m = len(al); R = _R(q, ns, rng); x = np.exp(q["lx"](f.xr(R))); g = rng.gamma(1 + x[:, :m])
    return rng.gamma(K + R)[:, None] * g / g.sum(1, keepdims=True), rng.gamma(np.asarray(bp[0]) + al * x[:, :m]) / (np.asarray(bp[1]) + x[:, m:]), R


def samp_pair(q, K, al, bp, ns, rng):
    al = np.asarray(al, float); R = _R(q, ns, rng); S1 = np.empty(ns); lb = np.empty((ns, 2)); X = f.xr(q["nd"])
    for r in np.unique(R):
        i = R == r; top = K + r; j = min(max(np.searchsorted(q["nd"], r), 1), len(X) - 1); w = (f.xr(r) - X[j - 1]) / (X[j] - X[j - 1]); n, lw = _n1pts(top); z = zc(n, top)
        ZZ = lambda jj: np.clip(z, q["BB"][jj][0][0], q["BB"][jj][0][-1])
        L = (1 - w) * q["F"][j - 1](ZZ(j - 1)) + w * q["F"][j](ZZ(j)) + lw; p = np.exp(L - L.max()); c = rng.choice(len(n), i.sum(), p=p / p.sum()); S1[i] = n[c] / top; s = z[c]
        lb[i] = np.stack([(1 - w) * np.interp(s, q["BB"][j - 1][0], q["BB"][j - 1][1][:, k]) + w * np.interp(s, q["BB"][j][0], q["BB"][j][1][:, k]) for k in (0, 1)], 1)
    N = np.stack([S1, 1 - S1], 1) * (K + R)[:, None]; ab = np.asarray(bp[0]) + al * N; g = rng.gamma(1 + N)
    return rng.gamma(K + R)[:, None] * g / g.sum(1, keepdims=True), rng.gamma(ab) / (np.exp(lb) * ab), R


def samp_indep(q, K, al, bp, ns, rng):
    W, Be, Rs = [], [], 0
    for k, c in enumerate(q["comp"]):
        R = rng.choice(len(c["qR"]), ns, p=c["qR"] / c["qR"].sum()); Nk = c["Kk"] + R; bb = np.exp(np.interp(f.xr(R), f.xr(q["nd"]), np.log(c["bb"])))
        W.append(rng.gamma(1 + Nk, 1 / (q["b"] + 1))); Be.append(rng.gamma(bp[0][k] + al[k] * Nk) / bb); Rs = Rs + R
    return np.stack(W, 1), np.stack(Be, 1), Rs


# ---------------------------------------------------------------- 最尤・MAP・ブートストラップ (S を閉じた形で消し、減衰つき Newton)
def _obj(x, T, mk, al, te, q, bp):
    """x: (C, 2m-1)、T, mk: (C, L)、q: (C,)。sum log f - q log F + 事前分布 と勾配。"""
    m = len(al); v, y = x[:, :m - 1], x[:, m - 1:]; be = np.exp(y); lv, l1 = special.log_expit(v), special.log_expit(-v); o = np.zeros((len(x), 1))
    la = np.concatenate([o, np.cumsum(l1, 1)], 1) + np.concatenate([lv, o], 1); lt = np.log(np.where(mk, T, 1.0))
    l = (la + al * y - special.gammaln(al))[:, None] + (al - 1) * lt[:, :, None] - be[:, None] * (T * mk)[:, :, None]
    M = l.max(2); P = np.exp(l - M[:, :, None]); W = P.sum(2); r = P / W[:, :, None] * mk[:, :, None]; p = np.exp(la)
    lF = np.log(np.maximum(special.gammainc(al, be * te), 1e-300)); Fk = np.exp(la + lF); F = np.maximum(Fk.sum(1), 1e-300)
    J = ((M + np.log(W)) * mk).sum(1) - q * np.log(F); A = r.sum(1) - q[:, None] * Fk / F[:, None]
    gy = al * r.sum(1) - be * (r * T[:, :, None]).sum(1) - q[:, None] * p * np.exp(al * np.log(be * te) - be * te - special.gammaln(al)) / F[:, None]
    if bp is not None: J = J + (bp[0] * y - y - bp[1] * be).sum(1); gy = gy + bp[0] - 1 - bp[1] * be
    s = special.expit(v); gv = np.stack([A[:, j] * (1 - s[:, j]) - A[:, j + 1:].sum(1) * s[:, j] for j in range(m - 1)], 1) if m > 1 else np.zeros((len(x), 0))
    return J, np.concatenate([gv, gy], 1), F


def ahead(x, al, te, end, q):
    """(te, end] の期待故障数 (S = q/F を代入)。"""
    m = len(al); v, be = x[:, :m - 1], np.exp(x[:, m - 1:]); o = np.zeros((len(x), 1)); p = np.exp(np.concatenate([o, np.cumsum(special.log_expit(-v), 1)], 1) + np.concatenate([special.log_expit(v), o], 1))
    return q * (p * np.maximum(special.gammaincc(al, be * te) - special.gammaincc(al, be * end), 0)).sum(1) / np.maximum((p * special.gammainc(al, be * te)).sum(1), 1e-300)


def newton(x, T, mk, al, te, q, bp, end, maxit=300):
    """返り値 x, J, 収束。収束: 続く 3 回で J の変化 <= 1e-6 かつ期待故障数の相対変化 <= 1e-3。"""
    al = np.asarray(al, float); x = x.copy(); C, d = x.shape; J, G, _ = _obj(x, T, mk, al, te, q, bp); lam = np.ones(C); cnt = np.zeros(C, int); act = np.arange(C); y0 = ahead(x, al, te, end, q)
    for _ in range(maxit):
        xa, Ta, ma, qa = x[act], T[act], mk[act], q[act]; H_ = np.empty((len(act), d, d))
        for j in range(d):
            e = np.zeros(d); e[j] = 1e-4; H_[:, j] = (_obj(xa + e, Ta, ma, al, te, qa, bp)[1] - _obj(xa - e, Ta, ma, al, te, qa, bp)[1]) / 2e-4
        w, V = np.linalg.eigh(np.nan_to_num(-(H_ + H_.transpose(0, 2, 1)) / 2)); st = np.einsum("cij,cj->ci", V, np.einsum("cji,cj->ci", V, G[act]) / (np.abs(w) + lam[act][:, None]))
        st *= np.minimum(1, 3 / np.maximum(np.abs(st).max(1), 1e-300))[:, None]; xn = np.clip(xa + st, -30, 30); Jn, Gn, _ = _obj(xn, Ta, ma, al, te, qa, bp); up = Jn >= J[act]
        dJ = np.where(up, Jn - J[act], 0); i = act[up]; x[i] = xn[up]; J[i] = Jn[up]; G[i] = Gn[up]; lam[act] = np.clip(np.where(up, lam[act] / 5, lam[act] * 5), 1e-9, 1e12)
        yn = ahead(x[act], al, te, end, qa); small = (dJ <= 1e-6) & (np.abs(yn - y0[act]) <= 1e-3 * np.maximum(y0[act], 1e-6)) & (up | (np.abs(st).max(1) < 1e-6)); y0[act] = yn
        cnt[act] = np.where(small, cnt[act] + 1, 0); act = act[cnt[act] < 3]
        if len(act) == 0: break
    c = np.ones(C, bool); c[act] = False; return x, J, c


def inits(t, al, n, rng):
    al = np.asarray(al, float); m = len(al); sd = np.where(np.arange(n) % 2 == 0, 1.5, 0.8)[:, None]; mean = np.exp(np.log(t.mean()) + sd * rng.normal(size=(n, m)))
    mean[0] = t.mean() * (np.linspace(.6, 1.6, m) if m > 1 else 1); return np.concatenate([rng.normal(0, 1, (n, m - 1)), np.log(al / mean)], 1)


def fit(t, te, al, bp, end, rng, n=20):
    """bp=None なら最尤、与えれば MAP ((omega_k, beta_k) の尺度の最頻値)。返り値 omega (1,m), beta (1,m), 情報。"""
    K = len(t); m = len(al); bp = None if bp is None else tuple(np.asarray(v, float) for v in bp); q = np.full(n, float(K if bp is None else K - m))
    T = np.tile(t, (n, 1)); x, J, c = newton(inits(t, al, n, rng), T, np.ones_like(T, bool), al, te, q, bp, end); i = int(np.argmax(J)); w, be, Fc = _par(x[i:i + 1], al, te, q[:1])
    return w, be, dict(obj=float(J[i] + K * np.log(K) - K) if bp is None else float(J[i]), conv=bool(c[i]), nc=int((~c).sum()), x=x[i], omega=float(w.sum()), div=int(w.sum() > 10 * K))


def _par(x, al, te, q):
    al = np.asarray(al, float); m = len(al); v, be = x[:, :m - 1], np.exp(x[:, m - 1:]); o = np.zeros((len(x), 1)); p = np.exp(np.concatenate([o, np.cumsum(special.log_expit(-v), 1)], 1) + np.concatenate([special.log_expit(v), o], 1))
    F = np.maximum((p * special.gammainc(al, be * te)).sum(1), 1e-300); return (q / F)[:, None] * p, be, F


def boot(t, te, al, w, be, x0, end, B, rng, nst=5):
    al_ = np.asarray(al, float); m = len(al); F = special.gammainc(al_, be[0] * te); mu = w[0] * F; ds, red = [], 0
    while len(ds) < B:
        k = rng.poisson(mu.sum())
        if k <= 1: red += 1; continue
        z = rng.choice(m, k, p=mu / mu.sum()); ds.append(np.clip(special.gammaincinv(al_[z], np.maximum(rng.random(k) * F[z], 1e-300)) / be[0][z], te * 1e-9, te))
    X, J, C = [], [], []
    for c in range(0, B, 100):                                              # 100 標本ずつ。長さの近いものをまとめる必要はない
        D = ds[c:c + 100]; L = max(map(len, D)); T = np.zeros((len(D) * nst, L)); mk = np.zeros(T.shape, bool); x = np.empty((len(T), 2 * m - 1))
        for j, d in enumerate(D): T[nst * j:nst * (j + 1), :len(d)] = d; mk[nst * j:nst * (j + 1), :len(d)] = True; x[nst * j] = np.clip(x0, -10, 10); x[nst * j + 1:nst * (j + 1)] = inits(d, al, nst, rng)[1:]
        a, b_, k = newton(x, T, mk, al_, te, mk.sum(1).astype(float), None, end, 200); i = np.argmax(b_.reshape(-1, nst), 1) + nst * np.arange(len(D)); X.append(a[i]); C.append(k[i])
    X = np.concatenate(X); W, Be, _ = _par(X, al, te, np.array([len(d) for d in ds], float)); return W, Be, dict(redraw=red, nc=int((~np.concatenate(C)).sum()))
