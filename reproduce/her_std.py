"""標準パッケージによる照合 (EXPERIMENT_PLAN_her_std.md)。
<vb-srm python> her_std.py quad N   -> results/her_std_quad.jsonl
<vb-nuts python> her_std.py nuts    -> results/her_std_nuts.jsonl     smoke: 合成データ 1 本"""
import json, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np
from scipy import integrate, optimize, special, stats
import her_between as b, her_ref as r, srm_bayes as s
from her_between_timing import cut
PR = {"main": (2, 1), "sh1": (1, 1), "sh4": (4, 1), "sc2": (2, 2)}


def load(sy, fr):
    d = s.Data.read(f"data/musa/{sy}.csv"); t, tc = cut(sy, fr); return t / tc, d.te / tc, len(d.t) - len(t)


def nb(y, K, p): return special.gammaln(K + y) - special.gammaln(K) - special.gammaln(y + 1) + K * np.log(p) + special.xlogy(y, 1 - p)


def quad(t, end, y, al, bp, rtol=1e-4, maxsub=20000):
    """[周辺尤度, 予測確率 P(N(1,end]=y)] を同時に積分。S | x ~ Gamma(K, F) なので予測は負の二項。"""
    al = np.asarray(al, float); m = len(al); K = len(t); mb, pb = (np.asarray(v, float) for v in bp); c = np.r_[np.zeros(m - 1), np.log(al)]
    def L(x): return r.logpost(np.clip(x, -300, 300), t, 1.0, al, (mb, pb))
    best = max((optimize.minimize(lambda z: -max(L(z[None])[0][0], -1e10), c + d, method="Nelder-Mead", options=dict(maxiter=4000)) for d in (0, 1, -1)), key=lambda q: -q.fun); M = -best.fun
    def f(z):
        x = z + c; l, F, _ = L(x); lp = np.concatenate([np.zeros((len(x), 1)), np.cumsum(special.log_expit(-x[:, :m - 1]), 1)], 1) + np.concatenate([special.log_expit(x[:, :m - 1]), np.zeros((len(x), 1))], 1)
        be = np.exp(np.clip(x[:, m - 1:], -300, 300)); D = (np.exp(lp) * (special.gammainc(al, be * end) - special.gammainc(al, be))).sum(1)
        g = np.where(l > -np.inf, np.exp(l - M), 0.0)
        with np.errstate(all="ignore"): q = np.exp(nb(y, K, F / (F + D)))
        return np.stack([g, g * np.nan_to_num(q)], 1)
    d = 2 * m - 1; t0 = time.perf_counter()
    o = integrate.cubature(f, [-np.inf] * d, [np.inf] * d, rule="gk21" if d == 1 else "genz-malik", rtol=rtol, atol=0, max_subdivisions=maxsub)
    z = M + np.log(o.estimate[0]) + special.gammaln(K) + special.gammaln(m) + (mb * np.log(pb) - special.gammaln(mb)).sum()
    return dict(logz=float(z), ls=float(np.log(o.estimate[1] / o.estimate[0])), rel=[float(v) for v in o.error / o.estimate], ok=o.status == "converged", sub=int(o.subdivisions), time=time.perf_counter() - t0)


def qjob(a):
    sy, fr = a; t, end, y = load(sy, fr); o = dict(sys=sy, frac=fr, K=len(t), y=y, res={})
    for pn, (sh, sl) in PR.items():
        o["res"][pn] = {}
        for al in b.SHAPES:
            if len(al) <= 2:
                try: o["res"][pn][str(al)] = quad(t, end, y, al, r.bprior(al, 1.0, sh, sl))
                except Exception as e: o["res"][pn][str(al)] = dict(err=f"{type(e).__name__} {e}"[:200])
    return o


def nuts(t, end, y, al, bp, seed):
    import jax, jax.numpy as jnp, numpyro, numpyro.distributions as D
    from numpyro.infer import MCMC, NUTS
    from numpyro.diagnostics import summary
    al_ = jnp.array(al, float); K = len(t); T = jnp.array(t)
    def model():
        be = numpyro.sample("beta", D.Gamma(jnp.array(bp[0]), jnp.array(bp[1])).to_event(1)); pi = numpyro.sample("pi", D.Dirichlet(jnp.ones(len(al))))
        ls = numpyro.sample("logS", D.ImproperUniform(D.constraints.real, (), ()))          # p(S) = 1/S
        lf = jax.scipy.special.logsumexp(jnp.log(pi) + D.Gamma(al_, be).log_prob(T[:, None]), axis=1)
        numpyro.factor("lik", K * ls + lf.sum() - jnp.exp(ls) * (pi * jax.scipy.special.gammainc(al_, be)).sum())
    k = MCMC(NUTS(model, target_accept_prob=.95), num_warmup=2000, num_samples=5000, num_chains=4, chain_method="sequential", progress_bar=False)
    t0 = time.perf_counter(); k.run(jax.random.PRNGKey(seed)); el = time.perf_counter() - t0
    z = k.get_samples(True); q = summary(z); x = {n: np.asarray(v).reshape((-1,) + v.shape[2:]) for n, v in z.items()}
    G = lambda e: (x["pi"] * special.gammainc(np.asarray(al, float), x["beta"] * e)).sum(1); mu = np.exp(x["logS"]) * (G(end) - G(1.0))
    return dict(ls=float(special.logsumexp(stats.poisson.logpmf(y, mu)) - np.log(len(mu))), rhat=float(max(np.max(v["r_hat"]) for v in q.values())), ess=float(min(np.min(v["n_eff"]) for v in q.values())), div=int(k.get_extra_fields()["diverging"].sum()), time=el)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode in ("nuts", "smoke_nuts"):
        import jax; jax.config.update("jax_enable_x64", True)
    if mode.startswith("smoke"):
        g = np.random.default_rng(987); n = g.poisson(60); al = np.where(g.random(n) < .4, 1, 2); u = np.sort(g.gamma(al) / np.where(al == 1, 4.0, 2.5)); t = u[u <= .8] / .8; y = int(((u > .8) & (u <= 2)).sum()); print(len(t), y)
        for a in ([1], [1, 2], [1, 4]):
            bp = r.bprior(a, 1.0, 2, 1)
            if mode == "smoke": print(a, quad(t, 2.5, y, a, bp), "grid", r.grid(t, 1., a, bp)["logz"], flush=True)
            elif len(a) > 1: print(a, nuts(t, 2.5, y, a, bp, 1), flush=True)
        sys.exit()
    p = f"results/her_std_{mode}.jsonl"; assert not os.path.exists(p); J = [(a, q) for a in b.SYS for q in (.3, .5, .7)]
    with open(p, "w") as fo:
        if mode == "quad":
            from multiprocessing import Pool
            with Pool(int(sys.argv[2])) as P:
                for i, o in enumerate(P.imap_unordered(qjob, J)): fo.write(json.dumps(o) + "\n"); fo.flush(); print(i + 1, len(J), flush=True)
        else:
            for i, (sy, fr) in enumerate(J):
                t, end, y = load(sy, fr); o = dict(sys=sy, frac=fr, K=len(t), y=y, res={str(a): nuts(t, end, y, a, r.bprior(a, 1.0, 2, 1), 500 + i) for a in b.FIX}); fo.write(json.dumps(o) + "\n"); fo.flush(); print(i + 1, len(J), flush=True)
