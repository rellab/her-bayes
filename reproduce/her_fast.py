"""Hyper-Erlang 版の VB (i)(ii)(iii) の節点＋補間版、並列 MCMC、3 成分の格子 (EXPERIMENT_PLAN_her_between.md)。
事前分布: prior = (a, b, mb, pb)。omega_k ~ Gamma(a_k, b) 独立、beta_k ~ Gamma(mb_k, pb_k)。t は故障時刻、te は打ち切り時刻。"""
import numpy as np
from scipy import special
from scipy.interpolate import RectBivariateSpline, make_interp_spline

import her_bayes as h
import her_split as H

TAIL = 1e-12


def r_nodes(rmax, ratio):
    x = list(range(9))
    while x[-1] < rmax:
        x.append(max(x[-1] + 1, int(round(x[-1] * ratio))))
    return np.array(x, float)


def xr(R):
    return np.log(np.asarray(R, float) + 3.0)


def basis(nodes):
    """節点の値から全整数 0..nodes[-1] の値への線形写像 (3 次スプライン)。"""
    return make_interp_spline(xr(nodes), np.eye(len(nodes)), k=3)(xr(np.arange(int(nodes[-1]) + 1)))


def squarem(F, x, tol, maxit):
    """x (正のベクトル) の不動点。対数の尺度で外挿し、10 倍を超える外挿は使わない。"""
    for it in range(1, maxit + 1):
        x1 = F(x); x2 = F(x1)
        l0, l1, l2 = np.log(x), np.log(x1), np.log(x2)
        r, v = l1 - l0, l2 - 2 * l1 + l0
        st = min(-np.sqrt((r @ r) / max(v @ v, 1e-300)), -1.0)
        ln = l0 - 2 * st * r + st * st * v
        xn = np.exp(ln) if np.all(np.isfinite(ln)) and np.max(np.abs(ln - l0)) < np.log(10) else x2
        xn = F(xn)
        if not np.all(np.isfinite(xn)):
            xn = x2
        d = np.max(np.abs(np.log(xn / x)))
        x = xn
        if d < tol:
            return x, it, True
    return x, maxit, False


# ---------------------------------------------------------------- (i)
def vb_n_fast(t, te, alpha, prior, ratio=1.25, tol=1e-10, maxit=5000):
    a, b, mb, pb = (np.asarray(v, float) for v in prior)
    al = np.asarray(alpha, float); K, m = len(t), len(al); A = a.sum()
    lt = np.log(t)[:, None]; cst = (al - 1) * lt - special.gammaln(al)

    def step(x, r):
        n, sj = x[:m], x[m:]
        c, ab, bb = a + n, mb + al * n, pb + sj
        xi = ab / bb
        lw = special.digamma(c) - special.digamma(c.sum()) + al * (special.digamma(ab) - np.log(ab))
        lo = lw + al * np.log(xi) + cst - xi * t[:, None]
        M = lo.max(1); P = np.exp(lo - M[:, None]); W = P.sum(1); P /= W[:, None]
        sf0 = special.gammaincc(al, xi * te); u = np.exp(lw) * sf0; U = u.sum()
        n2 = P.sum(0) + r * u / U
        s2 = P.T @ t + r * u / U * al / xi * special.gammaincc(al + 1, xi * te) / np.maximum(sf0, 1e-300)
        return np.concatenate([n2, s2]), (M + np.log(W)).sum(), U

    x = np.concatenate([np.full(m, K / m), np.full(m, t.sum() / m)])
    if len(set(al)) < m:                                                  # 同じ形状があるときは対称な解を避け、時刻の順に分けて始める
        g = np.array_split(np.sort(t), m); x = np.array([max(len(v), 1) for v in g] + [v.sum() if len(v) else t.mean() for v in g], float)
    nodes, sol, f, nc, its = [], [], [], 0, 0
    const = A * np.log(b) - special.gammaln(A)
    known = lambda R: special.gammaln(A + K + R) - (A + K + R) * np.log(b + 1) - special.gammaln(R + 1)
    best, R = -np.inf, 0
    while True:
        if nodes:
            x = x * (K + R) / (K + nodes[-1])
        x, it, ok = squarem(lambda y: step(y, R)[0], x, tol, maxit)
        nc += not ok; its = max(its, it)
        _, sW, U = step(x, R)
        c, ab, bb = a + x[:m], mb + al * x[:m], pb + x[m:]
        rem = sW + R * np.log(U) + const - h._kl_dir(c, a) - h._kl_gamma(ab, bb, mb, pb).sum()
        nodes.append(R); sol.append(x.copy()); f.append(rem)
        v = rem + known(R); best = max(best, v)
        if R > 60 and v + np.log(R) < best + np.log(TAIL):
            break
        R = R + 1 if R < 8 else max(R + 1, int(round(R * ratio)))
    nd = np.array(nodes, float); Rg = np.arange(int(nd[-1]) + 1.0)
    L = make_interp_spline(xr(nd), np.array(f), k=3)(xr(Rg)) + known(Rg)
    bound = special.logsumexp(L)
    lx = make_interp_spline(xr(nd), np.log(np.array(sol)), k=3)          # 標本用: 任意の R での (n, s)
    return dict(p=np.exp(L - bound), bound=float(bound), nodes=len(nd), Rmax=int(nd[-1]), notconv=nc, iters=its, lx=lx)


# ---------------------------------------------------------------- (ii)
def _s_nodes(top, ns):
    """0..top の整数の節点。両端を密に。"""
    u = (1 - np.cos(np.linspace(0, np.pi, ns))) / 2
    return np.unique(np.concatenate([[0, 1, 2, top - 2, top - 1, top], np.round(u * top)])).astype(int)


def vb_pair_nodes(t, te, alpha, prior, ratio=1.25, ns=33, tol=1e-9, maxit=3000, nfine=401):
    a, b, mb, pb = (np.asarray(v, float) for v in prior)
    al = np.asarray(alpha, float); K = len(t)
    sg = (1 - np.cos(np.linspace(0, np.pi, nfine))) / 2                       # 共通の N1/(K+R) の格子
    known = lambda N1, N2: (special.gammaln(a[0] + N1) + special.gammaln(a[1] + N2) - special.gammaln(N1 + 1) - special.gammaln(N2 + 1))
    nodes, F, BB, nc, its, best, R, prev = [], [], [], 0, 0, -np.inf, 0, None
    while True:
        top = K + R; N1 = _s_nodes(top, ns); s = N1 / top
        ab = mb + al * np.stack([N1, top - N1], 1)
        init = ab / (al * K / t.sum()) if prev is None else np.exp(np.stack([np.interp(s, prev[0], prev[1][:, k]) for k in (0, 1)], 1)) * ab
        d, n_, it = H._pair_solve(t, te, al, a, b, mb, pb, N1, top - N1, init, tol, maxit)
        nc += n_; its = max(its, it)
        lb = np.log(d["bb"] / ab); prev = (s, lb)
        rem = d["L"] - known(N1, top - N1)
        F.append(make_interp_spline(s, rem, k=3)(sg)); BB.append(make_interp_spline(s, lb, k=3)(sg)); nodes.append(R)
        v = special.logsumexp(make_interp_spline(s, rem, k=3)(np.arange(top + 1) / top) + known(np.arange(top + 1.0), top - np.arange(top + 1.0)))
        best = max(best, v)
        if R > 60 and v + np.log(R) < best + np.log(TAIL):
            break
        R = R + 1 if R < 8 else max(R + 1, int(round(R * ratio)))
    nd = np.array(nodes, float)
    sp = RectBivariateSpline(xr(nd), sg, np.array(F), s=0)
    lR, ER, VR = [], [], []
    for R in range(int(nd[-1]) + 1):
        n1 = np.arange(K + R + 1.0)
        lR.append(special.logsumexp(sp(xr(R), n1 / (K + R))[0] + known(n1, K + R - n1)))
    lR = np.array(lR); bound = special.logsumexp(lR)
    return dict(p=np.exp(lR - bound), bound=float(bound), nodes=len(nd), Rmax=int(nd[-1]), notconv=nc, iters=its, sp=sp,
                BB=np.array(BB), nd=nd, sg=sg)


# ---------------------------------------------------------------- (iii)
def vb_indep_fast(t, te, alpha, prior, ratio=1.25, tol=1e-10, maxit=20000, rmax=400):
    a, b, mb, pb = (np.asarray(v, float) for v in prior)
    al = np.asarray(alpha, float); K, m = len(t), len(al)
    r = np.full((K, m), 1 / m)
    if m == 2:
        o = np.argsort(np.argsort(t)) / (K - 1); r = np.stack([1 - o, o], 1) * 0.5 + 0.25
    elif len(set(al)) < m:
        o = np.argsort(np.argsort(t)) * m // K; r = np.full((K, m), 0.4 / m); r[np.arange(K), o] += 0.6
    lcst = [(al[k] - 1) * np.log(t) - special.gammaln(al[k]) for k in range(m)]
    lbx = None; total = 0
    while True:
        nd = r_nodes(rmax, ratio); B = basis(nd); Rg = np.arange(len(B), dtype=float)
        bbs = [None] * m if lbx is None else [np.exp(np.interp(xr(nd), lbx[0], lbx[1][k])) for k in range(m)]
        for it in range(maxit):
            E = np.zeros((K, m)); Ls = []; comp = []; dmax = 0.0
            for k in range(m):
                Kk, Sk = r[:, k].sum(), r[:, k] @ t
                ab = mb[k] + al[k] * (Kk + nd)
                bb = ab / (al[k] * K / t.sum()) if bbs[k] is None else bbs[k]
                g = lambda z: pb[k] + Sk + nd * H.mtail(al[k], ab / z, te)
                for _ in range(200):                                        # 節点ごとに 1 変数なので Steffensen
                    y1 = g(bb); y2 = g(y1); den = y2 - 2 * y1 + bb
                    with np.errstate(all="ignore"):
                        z = bb - (y1 - bb) ** 2 / den
                    z = np.where(np.isfinite(z) & (z > y2 / 10) & (z < y2 * 10) & (z > pb[k]), z, y2)
                    dd = np.max(np.abs(z / bb - 1)); bb = z
                    if dd < 1e-12:
                        break
                bbs[k] = bb; xi = ab / bb
                cc = al[k] * (special.digamma(ab) - np.log(bb) - np.log(xi))
                lG = cc + np.log(np.maximum(special.gammaincc(al[k], xi * te), 1e-300))
                e0 = cc + al[k] * np.log(xi)                                # Eobs = e0(R) + lcst - xi(R) t
                rem = e0 * Kk + r[:, k] @ lcst[k] - xi * Sk + nd * lG - H.kl_g(ab, bb, mb[k], pb[k])
                awg = a[k] + Kk + Rg
                L = B @ rem + special.gammaln(awg) - awg * np.log(b + 1) - special.gammaln(Rg + 1) + a[k] * np.log(b) - special.gammaln(a[k])
                q = np.exp(L - special.logsumexp(L)); w = q @ B
                E[:, k] = q @ special.digamma(awg) - np.log(b + 1) + w @ e0 + lcst[k] - (w @ xi) * t
                Ls.append(special.logsumexp(L)); comp.append(dict(qR=q, Kk=Kk, bb=bb))
            r2 = np.exp(E - special.logsumexp(E, axis=1, keepdims=True))
            d = np.max(np.abs(r2 - r)); r = r2
            if d < tol:
                break
        total += it + 1
        tails = [float(c["qR"][-1] * rmax) for c in comp]
        if max(tails) < TAIL or rmax > 50000:
            break
        lbx = (xr(nd), [np.log(x) for x in bbs]); rmax *= 2
    ent = -(r * np.log(np.maximum(r, 1e-300))).sum()
    pR = comp[0]["qR"]
    for c in comp[1:]:
        pR = np.convolve(pR, c["qR"])
    return dict(p=pR, bound=float(sum(Ls) + ent), iters=total, Rmax=rmax, tails=tails, comp=comp, nd=nd, r=r, notconv=int(d >= tol))


def resid_moments(p):
    R = np.arange(len(p)); p = p / p.sum(); mu = p @ R
    return float(mu), float((p @ (R - mu) ** 2) ** .5)


# ---------------------------------------------------------------- 並列 MCMC (omega と割り当てを消した事後分布)
def logpost(x, t, te, al, prior):
    """x: (C, 2m-1) = 折れ棒の logit (m-1) と log beta (m)。log 密度 (x の尺度) と、omega を消した期待残存故障数。"""
    a, b, mb, pb = prior; m = len(al); K = len(t); C = len(x)
    v, y = x[:, :m - 1], x[:, m - 1:]; be = np.exp(y)
    lv, l1 = special.log_expit(v), special.log_expit(-v)
    cum = np.concatenate([np.zeros((C, 1)), np.cumsum(l1, 1)], 1)
    lp = cum + np.concatenate([lv, np.zeros((C, 1))], 1)
    rest = np.cumsum(a[::-1])[::-1]
    pr = (a[:-1] * lv + rest[1:] * l1).sum(1) + (mb * y - pb * be).sum(1)
    lt = np.log(t)
    G = np.exp(lp + al * y - special.gammaln(al))[:, None, :] * np.exp((al - 1) * lt[:, None] - be[:, None, :] * t[:, None])
    F = (np.exp(lp) * special.gammainc(al, be * te)).sum(1); S = (np.exp(lp) * special.gammaincc(al, be * te)).sum(1)
    with np.errstate(divide="ignore"):
        L = np.log(G.sum(2)).sum(1) + pr - (a.sum() + K) * np.log(b + F)
    return np.where(np.isfinite(L), L, -np.inf), (a.sum() + K) / (b + F) * S


def ess_rhat(z):
    """z: (steps, chains)。split R-hat と有効標本数 (鎖ごとの自己相関の平均、Geyer の初期正列)。"""
    n = len(z) // 2; s = np.concatenate([z[:n], z[n:2 * n]], 1)
    W = s.var(0, ddof=1).mean(); Bv = s.mean(0).var(ddof=1); vp = W * (n - 1) / n + Bv
    c = s - s.mean(0); f = np.fft.rfft(c, 2 * n, axis=0); ac = np.fft.irfft(f * f.conj(), axis=0)[:n].mean(1) / n
    rho = 1 - (W - ac * n / (n - 1)) / vp; tau, k = 1.0, 1
    while k + 1 < n and rho[k] + rho[k + 1] > 0:
        tau += 2 * (rho[k] + rho[k + 1]); k += 2
    return float(np.sqrt(vp / W)), float(s.size / tau)


def demc(t, te, alpha, prior, C=100, seed=1, n0=1000, ess=2000, rhat=1.01, nmax=256000):
    pr = tuple(np.asarray(v, float) for v in prior); al = np.asarray(alpha, float); m = len(al); d = 2 * m - 1
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(0, 1.5, (C, m - 1)), np.log(al / te) + rng.normal(0, 1, (C, m))], 1)
    L, e = logpost(x, t, te, al, pr)
    hf = C // 2; idx = [np.arange(hf), np.arange(hf, C)]
    Z, X, acc, n = [], [], 0, 0; g0 = 2.38 / np.sqrt(2 * d); target = n0
    while True:
        while n < target:
            for g in (0, 1):
                me, ot = idx[g], idx[1 - g]
                i = rng.integers(0, hf, hf); j = (i + rng.integers(1, hf, hf)) % hf
                gam = 1.0 if n % 10 == 9 else g0 * np.exp(rng.normal(0, 0.3, (hf, 1)))
                y = x[me] + gam * (x[ot[i]] - x[ot[j]]) + rng.normal(0, 1e-3, (hf, d))
                Ly, ey = logpost(y, t, te, al, pr)
                ok = np.log(rng.random(hf)) < Ly - L[me]
                x[me[ok]], L[me[ok]], e[me[ok]] = y[ok], Ly[ok], ey[ok]; acc += ok.sum()
            Z.append(np.log(e)); X.append(x.copy()); n += 1
        z = np.array(Z[n // 2:]); R, es = ess_rhat(z)                          # 前半は捨てる
        if (R <= rhat and es >= ess) or n >= nmax:
            return dict(z=z, x=np.array(X[n // 2:]), rhat=R, ess=es, steps=n, acc=acc / (n * C), notconv=int(not (R <= rhat and es >= ess)))
        target = 2 * n


# ---------------------------------------------------------------- 3 成分の 5 次元格子
def grid3(t, te, alpha, prior, n=(16, 20), box=None):
    """box: 各軸の範囲 (並列 MCMC の標本の範囲を外へ広げたもの)。台形則。"""
    a, b, mb, pb = (np.asarray(v, float) for v in prior); al = np.asarray(alpha, float); K = len(t)
    ax = [np.linspace(lo, hi, n[0] if k < 2 else n[1]) for k, (lo, hi) in enumerate(box)]
    be = [np.exp(y) for y in ax[2:]]
    G = [np.exp(H.logg(t[None], al[k], be[k][:, None])) for k in range(3)]
    F = [special.gammainc(al[k], be[k] * te) for k in range(3)]
    pb_ = [mb[k] * ax[2 + k] - pb[k] * be[k] for k in range(3)]
    prb = pb_[0][:, None, None] + pb_[1][None, :, None] + pb_[2][None, None]
    lz, num = [], []
    for v1 in ax[0]:
        for v2 in ax[1]:
            p1, p2 = special.expit(v1), special.expit(v2); p = (p1, (1 - p1) * p2, (1 - p1) * (1 - p2))
            m12 = p[0] * G[0][:, None] + p[1] * G[1][None]                      # (n,n,K)
            ll = np.zeros((n[1],) * 3)
            for c in range(0, K, 8):                                           # 8 件ずつ積をとってから log
                q = np.ones_like(ll); sc = 0.0
                for i in range(c, min(c + 8, K)):
                    s = G[0][:, i].max() + G[1][:, i].max() + G[2][:, i].max()
                    q *= (m12[:, :, i, None] + p[2] * G[2][None, None, :, i]) / s; sc += np.log(s)
                with np.errstate(divide="ignore"):
                    ll += np.log(q) + sc
            mF = p[0] * F[0][:, None, None] + p[1] * F[1][None, :, None] + p[2] * F[2][None, None]
            L = ll + prb - (a.sum() + K) * np.log(b + mF) + a[0] * np.log(p1) + (a[1] + a[2]) * np.log1p(-p1) + a[1] * np.log(p2) + a[2] * np.log1p(-p2)
            M = L.max(); P = np.exp(L - M)
            lz.append(M + np.log(P.sum())); num.append(M + np.log((P * (a.sum() + K) / (b + mF) * (1 - mF)).sum()))
    lZ = special.logsumexp(lz)
    return float(lZ + sum(np.log(x[1] - x[0]) for x in ax)), float(np.exp(special.logsumexp(num) - lZ))
