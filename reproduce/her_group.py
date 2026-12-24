"""グループデータ (区間ごとの件数) と故障時刻の両方を扱う Hyper-Erlang 型の推定 (EXPERIMENT_PLAN_her_group.md)。
モデル・事前分布は her_ref.py と同じ (p(S)=1/S, pi ~ Dir(1), beta_k ~ Gamma)。時間は打ち切り時刻を 1 にそろえて渡す。"""
import time, types
import numpy as np
from scipy import integrate, optimize, special
from scipy.interpolate import make_interp_spline
import her_bayes as h, her_fast as f, her_ref as r, her_split as H


def lcell(al, be, lo, d):
    """log{G(lo+d) - G(lo)} (形状 al は整数、率 be)。正の項だけの和なので桁落ちしない。引数は互いに broadcast。"""
    al = int(al); x = be * lo; s = 0.0; p = 1.0                              # p = x^i / i!, i = al-1-j
    with np.errstate(over="ignore", invalid="ignore"):
        for i in range(al): s = s + p * special.gammainc(al - i, be * d); p = p * x / (i + 1)
    with np.errstate(all="ignore"): return np.nan_to_num(np.log(s) - x, nan=-np.inf, posinf=-np.inf)      # 率が極端に大きいときのあふれは確率 0 とする


class Obs:
    """Obs(t=故障時刻) または Obs(edges=区間の端 (0 から), x=件数)。cells: 区間ごとの log 密度 (確率) と期待時刻。n: 重み (件数)。"""
    def __init__(s, t=None, edges=None, x=None):
        s.grouped = t is None
        if s.grouped:
            e = np.asarray(edges, float); x = np.asarray(x, float); s.edges, s.xall = e, x; i = x > 0
            s.lo, s.d, s.n = e[:-1][i], np.diff(e)[i], x[i]; s.mid = s.lo + s.d / 2; s.te = e[-1]
        else: s.t = s.mid = np.asarray(t, float); s.n = np.ones(len(s.t))
        s.K = int(s.n.sum()); s.pts = np.repeat(s.mid, s.n.astype(int)); s.const = -special.gammaln(s.n + 1).sum()

    def cell(s, al, be):
        """be: スカラーか (C,1)。返り値 (log 密度, E[T | 区間])。"""
        if not s.grouped: return al * np.log(be) + (al - 1) * np.log(s.t) - be * s.t - special.gammaln(al), np.broadcast_to(s.t, np.broadcast(be, s.t).shape)
        l = lcell(al, be, s.lo, s.d)
        with np.errstate(invalid="ignore"): return l, al / be * np.exp(lcell(al + 1, be, s.lo, s.d) - l)

    def cells(s, al, be): z = [s.cell(a, b) for a, b in zip(al, be)]; return np.stack([v[0] for v in z], 1), np.stack([v[1] for v in z], 1)


# ---------------------------------------------------------------- VB-i (her_ref.vb_n の観測部分を Obs に替えたもの)
def vb_n(D, alpha, bp, te=1.0, ratio=1.25, tol=1e-9, maxit=5000, cap=1e8, tail=1e-5):
    mb, pb = (np.asarray(v, float) for v in bp); al = np.asarray(alpha, float); K, m = D.K, len(al); a = np.ones(m); t = D.pts

    def step(x, R):
        n, sj = x[:m], x[m:]; c, ab, bb = a + n, mb + al * n, pb + sj; xi = ab / bb
        lw = special.digamma(c) - special.digamma(c.sum()) + al * (special.digamma(ab) - np.log(ab))
        lg, mo = D.cells(al, xi); lo = lw + lg
        M = lo.max(1); P = np.exp(lo - M[:, None]); W = P.sum(1); P = P / W[:, None] * D.n[:, None]
        sf0 = special.gammaincc(al, xi * te); u = np.exp(lw) * sf0; U = u.sum()
        s2 = (P * mo).sum(0) + R * u / U * al / xi * special.gammaincc(al + 1, xi * te) / np.maximum(sf0, 1e-300)
        return np.concatenate([P.sum(0) + R * u / U, s2]), (D.n * (M + np.log(W))).sum(), U

    x = np.concatenate([np.full(m, K / m), np.full(m, t.sum() / m)])
    if len(set(al)) < m:
        g = np.array_split(np.sort(t), m); x = np.array([max(len(v), 1) for v in g] + [v.sum() if len(v) else t.mean() for v in g], float)
    nodes, sol, fv, nc, its, best, R = [], [], [], 0, 0, -np.inf, 0
    while True:
        if len(nodes) > 10:
            e = np.log((K + R) / (K + nodes[-1])) / np.log((K + nodes[-1]) / (K + nodes[-2])); x = sol[-1] * (sol[-1] / sol[-2]) ** e
        elif nodes: x = x * (K + R) / (K + nodes[-1])
        x, it, ok = f.squarem(lambda y: step(y, R)[0], x, tol, maxit); nc += not ok; its = max(its, it)
        _, sW, U = step(x, R); c, ab, bb = a + x[:m], mb + al * x[:m], pb + x[m:]
        rem = sW + D.const + R * np.log(U) - h._kl_dir(c, a) - h._kl_gamma(ab, bb, mb, pb).sum() + float(r.lgr(K, float(R)))
        nodes.append(R); sol.append(x.copy()); fv.append(rem); best = max(best, rem + np.log(R + 1.0))
        if (R > 60 and rem + np.log(R) < best + np.log(tail)) or R >= cap: break
        R = R + 1 if R < 8 else max(R + 1, int(round(R * ratio)))
    nd = np.array(nodes, float); Rq, lwq = r.quad(nd[-1]); L = make_interp_spline(f.xr(nd), np.array(fv), k=3)(f.xr(Rq)) + lwq; bound = special.logsumexp(L)
    return dict(R=Rq, p=np.exp(L - bound), bound=float(bound), nodes=len(nd), Rmax=float(nd[-1]), notconv=nc, iters=its, lx=make_interp_spline(f.xr(nd), np.log(np.array(sol)), k=3))


# ---------------------------------------------------------------- VB-iii (her_fast.vb_indep_fast の観測部分を Obs に替えたもの)
def _indep(D, alpha, prior, te=1.0, ratio=1.25, tol=1e-10, maxit=20000, rmax=400):
    """区間内の時刻も潜在変数で、q(z, T) ∝ exp(E0_k) T^{a-1} e^{-xb_k T}/Gamma(a) (xb_k = E[xi_k])。
    mo = E[T | 区間, k]、lc = E[log T^{a-1}/Gamma(a)] + T のエントロピー (時刻データなら定数)。"""
    a, b, mb, pb = (np.asarray(v, float) for v in prior); al = np.asarray(alpha, float); K, m = D.K, len(al); n = D.n; M = len(n)
    c = np.cumsum(n) - (n + 1) / 2 if D.grouped else np.argsort(np.argsort(D.t)).astype(float); rr = np.full((M, m), 1 / m)      # 順位
    if m == 2: o = c / (K - 1); rr = np.stack([1 - o, o], 1) * 0.5 + 0.25
    elif len(set(al)) < m: o = np.minimum((c * m // K).astype(int), m - 1); rr = np.full((M, m), 0.4 / m); rr[np.arange(M), o] += 0.6
    def lat(k, xb): lg, mo = D.cell(al[k], xb); lq = lg - al[k] * np.log(xb); return mo, (lq + xb * mo), lq
    mean = D.pts.sum() / K; Lk = [lat(k, al[k] / mean) for k in range(m)]; mo = [z[0] for z in Lk]; lc = [z[1] for z in Lk]; xb = [al[k] / mean for k in range(m)]; lbx = None; total = 0
    while True:
        nd = f.r_nodes(rmax, ratio); B = f.basis(nd); Rg = np.arange(len(B), dtype=float); bbs = [None] * m if lbx is None else [np.exp(np.interp(f.xr(nd), lbx[0], lbx[1][k])) for k in range(m)]
        for it in range(maxit):
            E = np.zeros((M, m)); Ls, comp, dx = [], [], 0.0
            for k in range(m):
                w_ = n * rr[:, k]; Kk, Sk = w_.sum(), w_ @ mo[k]; ab = mb[k] + al[k] * (Kk + nd); bb = ab / (al[k] / mean) if bbs[k] is None else bbs[k]
                g = lambda z: pb[k] + Sk + nd * H.mtail(al[k], ab / z, te)
                for _ in range(200):
                    y1 = g(bb); y2 = g(y1); den = y2 - 2 * y1 + bb
                    with np.errstate(all="ignore"): z = bb - (y1 - bb) ** 2 / den
                    z = np.where(np.isfinite(z) & (z > y2 / 10) & (z < y2 * 10) & (z > pb[k]), z, y2); dd = np.max(np.abs(z / bb - 1)); bb = z
                    if dd < 1e-12: break
                bbs[k] = bb; xi = ab / bb; cc = al[k] * (special.digamma(ab) - np.log(bb) - np.log(xi)); lG = cc + np.log(np.maximum(special.gammaincc(al[k], xi * te), 1e-300)); e0 = cc + al[k] * np.log(xi)
                rem = e0 * Kk + w_ @ lc[k] - xi * Sk + nd * lG - H.kl_g(ab, bb, mb[k], pb[k]); awg = a[k] + Kk + Rg
                L = B @ rem + special.gammaln(awg) - awg * np.log(b + 1) - special.gammaln(Rg + 1) + a[k] * np.log(b) - special.gammaln(a[k])
                q = np.exp(L - special.logsumexp(L)); w = q @ B; x1 = float(w @ xi); dx = max(dx, abs(np.log(x1 / xb[k]))) if D.grouped else 0.0; xb[k] = x1; mo[k], lc[k], lq = lat(k, x1)
                E[:, k] = q @ special.digamma(awg) - np.log(b + 1) + w @ e0 + lq; Ls.append(special.logsumexp(L)); comp.append(dict(qR=q, Kk=Kk, bb=bb))
            r2 = np.exp(E - special.logsumexp(E, axis=1, keepdims=True)); d = max(np.max(np.abs(r2 - rr)), dx); rr = r2
            if d < tol: break
        total += it + 1; tails = [float(c_["qR"][-1] * rmax) for c_ in comp]
        if max(tails) < f.TAIL or rmax > 50000: break
        lbx = (f.xr(nd), [np.log(v) for v in bbs]); rmax *= 2
    ent = -(n[:, None] * rr * np.log(np.maximum(rr, 1e-300))).sum()
    return dict(bound=float(sum(Ls) + ent + D.const), iters=total, Rmax=rmax, tails=tails, comp=comp, nd=nd, notconv=int(d >= tol))


def vb_indep(D, alpha, bp, tol=1e-8, maxit=100):
    m = len(alpha); S = 2.0 * D.K; hist = []
    for it in range(1, maxit + 1):
        b = m / S; q = _indep(D, alpha, ([1.0] * m, b, *bp)); S2 = sum((1 + c["Kk"] + c["qR"] @ np.arange(len(c["qR"]))) for c in q["comp"]) / (b + 1); hist.append((np.log(S), np.log(S2)))
        if abs(hist[-1][1] - hist[-1][0]) < tol: break
        z = hist[-1][1]
        if len(hist) > 1:
            (x0, y0), (x1, y1) = hist[-2:]; d = (y1 - x1) - (y0 - x0)
            if d != 0: z2 = x1 - (y1 - x1) * (x1 - x0) / d; z = z2 if abs(z2 - x1) < 2 else z
        S = float(np.exp(z))
    q["b"] = b; q["outer"] = it; q["notconv"] = int(q["notconv"] or it == maxit); q["bound"] += m - m * np.log(m) + special.gammaln(m); return q


# ---------------------------------------------------------------- 最尤・MAP・ブートストラップ
def _split(x, m):
    v = x[:, :m - 1]; o = np.zeros((len(x), 1)); lv, l1 = special.log_expit(v), special.log_expit(-v)
    return np.concatenate([o, np.cumsum(l1, 1)], 1) + np.concatenate([lv, o], 1), x[:, m - 1:], lv, l1


def obj_for(lo, d):
    """her_ref._obj のグループ版。mk に件数 (C, 区間) を渡す。d log g / d log beta = al - beta E[T|区間]。"""
    def _obj(x, T, X, al, te, q, bp):
        m = len(al); la, y, _, _ = _split(x, m); be = np.exp(y); lg = np.stack([lcell(al[k], be[:, k:k + 1], lo, d) for k in range(m)], 2)
        mo = np.stack([al[k] / be[:, k:k + 1] * np.exp(lcell(al[k] + 1, be[:, k:k + 1], lo, d) - lg[:, :, k]) for k in range(m)], 2)
        l = la[:, None] + np.maximum(lg, -1e4); M = l.max(2); P = np.exp(l - M[:, :, None]); W = P.sum(2); R = P / W[:, :, None] * X[:, :, None]; p = np.exp(la)
        lF = np.log(np.maximum(special.gammainc(al, be * te), 1e-300)); Fk = np.exp(la + lF); F = np.maximum(Fk.sum(1), 1e-300)
        J = ((M + np.log(W)) * X).sum(1) - q * np.log(F); A = R.sum(1) - q[:, None] * Fk / F[:, None]
        gy = al * R.sum(1) - be * (R * np.nan_to_num(mo)).sum(1) - q[:, None] * p * np.exp(al * np.log(be * te) - be * te - special.gammaln(al)) / F[:, None]
        if bp is not None: J = J + (bp[0] * y - y - bp[1] * be).sum(1); gy = gy + bp[0] - 1 - bp[1] * be
        s = special.expit(x[:, :m - 1]); gv = np.stack([A[:, j] * (1 - s[:, j]) - A[:, j + 1:].sum(1) * s[:, j] for j in range(m - 1)], 1) if m > 1 else np.zeros((len(x), 0))
        return J, np.concatenate([gv, gy], 1), F
    return _obj


def newton_for(lo, d):
    """her_ref.newton をそのまま使い、目的関数だけ差し替える。"""
    return types.FunctionType(r.newton.__code__, {**r.__dict__, "_obj": obj_for(lo, d)}, "newton_g", r.newton.__defaults__)


def fit(D, al, bp, end, rng, n=20, te=1.0):
    K = D.K; m = len(al); bp = None if bp is None else tuple(np.asarray(v, float) for v in bp); q = np.full(n, float(K if bp is None else K - m)); X = np.tile(D.n, (n, 1))
    x, J, c = newton_for(D.lo, D.d)(r.inits(D.pts, al, n, rng), X, X, al, te, q, bp, end); i = int(np.argmax(J)); w, be, _ = r._par(x[i:i + 1], al, te, q[:1])
    return w, be, dict(obj=float(J[i] + (K * np.log(K) - K + D.const if bp is None else 0)), conv=bool(c[i]), nc=int((~c).sum()), x=x[i], omega=float(w.sum()), div=int(w.sum() > 10 * K))


def boot(D, al, w, be, x0, end, B, rng, nst=5, te=1.0):
    al_ = np.asarray(al, float); m = len(al); lo, d = D.edges[:-1], np.diff(D.edges); mu = sum(w[0, k] * np.exp(lcell(al[k], be[0, k], lo, d)) for k in range(m)); nw = newton_for(lo, d); ds, red = [], 0
    while len(ds) < B:
        x = rng.poisson(mu)
        if x.sum() <= 1: red += 1; continue
        ds.append(x.astype(float))
    X, C = [], []
    for c in range(0, B, 100):
        G = np.array(ds[c:c + 100]); T = np.repeat(G, nst, 0); x = np.empty((len(T), 2 * m - 1))
        for j, g in enumerate(G): x[nst * j] = np.clip(x0, -10, 10); x[nst * j + 1:nst * (j + 1)] = r.inits(np.repeat(lo + d / 2, g.astype(int)), al, nst, rng)[1:]
        keep = T.sum(0) > 0; nk = newton_for(lo[keep], d[keep]); T = T[:, keep]
        a, J, k = nk(x, T, T, al_, te, T.sum(1), None, end, 200); i = np.argmax(J.reshape(-1, nst), 1) + nst * np.arange(len(G)); X.append(a[i]); C.append(k[i])
    X = np.concatenate(X); W, Be, _ = r._par(X, al, te, np.array([g.sum() for g in ds])); return W, Be, dict(redraw=red, nc=int((~np.concatenate(C)).sum()))


# ---------------------------------------------------------------- 標準パッケージ: scipy の cubature と NumPyro の NUTS
def quad(D, end, y, al, bp, rtol=1e-4, maxsub=20000):
    """her_std.quad のグループ版。返り値: 周辺尤度と P(N(1,end]=y) の対数。"""
    al = np.asarray(al, float); m = len(al); K = D.K; mb, pb = (np.asarray(v, float) for v in bp); c = np.r_[np.zeros(m - 1), np.log(al)]
    def L(x):
        x = np.clip(x, -300, 300); la, yy, lv, l1 = _split(x, m); be = np.exp(yy); lg = np.stack([D.cell(al[k], be[:, k:k + 1])[0] for k in range(m)], 2)
        F = (np.exp(la) * special.gammainc(al, be)).sum(1); A = (np.exp(la) * (special.gammainc(al, be * end) - special.gammainc(al, be))).sum(1)
        with np.errstate(all="ignore"): v = (D.n * special.logsumexp(la[:, None] + lg, axis=2)).sum(1) + (lv + np.arange(m - 1, 0, -1) * l1).sum(1) + (mb * yy - pb * be).sum(1) - K * np.log(F)
        return np.where(np.isfinite(v), v, -np.inf), F, A
    M = max(-optimize.minimize(lambda z: -max(L(z[None])[0][0], -1e10), c + s, method="Nelder-Mead", options=dict(maxiter=4000)).fun for s in (0, 1, -1))
    def fn(z):
        l, F, A = L(z + c); g = np.where(l > -np.inf, np.exp(l - M), 0.0)
        with np.errstate(all="ignore"): q = np.exp(special.gammaln(K + y) - special.gammaln(K) - special.gammaln(y + 1) + K * np.log(F / (F + A)) + special.xlogy(y, A / (F + A)))
        return np.stack([g, g * np.nan_to_num(q)], 1)
    d = 2 * m - 1; o = integrate.cubature(fn, [-np.inf] * d, [np.inf] * d, rule="gk21" if d == 1 else "genz-malik", rtol=rtol, atol=0, max_subdivisions=maxsub)
    return dict(logz=float(M + np.log(o.estimate[0]) + special.gammaln(K) + special.gammaln(m) + (mb * np.log(pb) - special.gammaln(mb)).sum() + D.const), ls=float(np.log(o.estimate[1] / o.estimate[0])), ok=o.status == "converged")


def nuts(D, al, bp, seed):
    import jax; jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp, numpyro, numpyro.distributions as ds
    from numpyro.infer import MCMC, NUTS
    from numpyro.diagnostics import summary
    a = jnp.array(al, float); K = D.K; G = jax.scipy.special.gammainc
    if D.grouped: lo, n = jnp.array(D.lo), jnp.array(D.n); du, ix = np.unique(np.round(D.d, 14), return_inverse=True); du = jnp.array(du)      # 区間幅は重複をまとめる
    else: T, n = jnp.array(D.t), jnp.ones(K)
    def lcellj(k, be):
        x = be * lo; s, p = 0.0, 1.0
        for i in range(k): s = s + p * G(float(k - i), be * du)[ix]; p = p * x / (i + 1)
        return jnp.log(s) - x
    def model():
        be = numpyro.sample("beta", ds.Gamma(jnp.array(bp[0]), jnp.array(bp[1])).to_event(1)); pi = numpyro.sample("pi", ds.Dirichlet(jnp.ones(len(al)))); ls = numpyro.sample("logS", ds.ImproperUniform(ds.constraints.real, (), ()))
        lg = jnp.stack([lcellj(k, be[j]) for j, k in enumerate(al)], 1) if D.grouped else ds.Gamma(a, be).log_prob(T[:, None])
        numpyro.factor("lik", K * ls + (n * jax.scipy.special.logsumexp(jnp.log(pi) + lg, axis=1)).sum() - jnp.exp(ls) * (pi * G(a, be)).sum())
    k = MCMC(NUTS(model, target_accept_prob=.95), num_warmup=2000, num_samples=5000, num_chains=4, chain_method="sequential", progress_bar=False)
    t0 = time.perf_counter(); k.run(jax.random.PRNGKey(seed)); z = {u: np.asarray(v) for u, v in k.get_samples(True).items()}; el = time.perf_counter() - t0
    q = summary(z); x = {u: v.reshape((-1,) + v.shape[2:]) for u, v in z.items()}
    return np.exp(x["logS"])[:, None] * x["pi"], x["beta"], dict(time=el, rhat=float(max(np.max(v["r_hat"]) for v in q.values())), ess=float(min(np.min(v["n_eff"]) for v in q.values())), div=int(k.get_extra_fields()["diverging"].sum()))


def load(sy, frac=1.0):
    """日ごとの件数。故障数が frac に達した日の終わりを 1 とする。返り値 Obs, 全期間の終わり, 残りの件数。"""
    import csv
    v = [(float(a["time"]), float(a["fault"])) for a in csv.DictReader(open(f"data/musa/{sy}g.csv"))]; e = np.concatenate([[0], np.cumsum([a for a, _ in v])]); x = np.array([b for _, b in v])
    j = len(x) if frac >= 1 else int(np.argmax(np.cumsum(x) >= np.ceil(frac * x.sum() - 1e-9))) + 1
    return Obs(edges=e[:j + 1] / e[j], x=x[:j]), e[-1] / e[j], int(x[j:].sum())
