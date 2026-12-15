#!/usr/bin/env python3
"""Revision analyses that re-train the deep selectors (DFS-AE, PERSIST-style, CADA-AE, XC-CADA-AE).

Usage (from the repository folder, next to pipeline.py, methods.py, rev_data.py, rev_analyses.py):
    export OAC_DATA=/path/to/data          # folder with the GEO files (see README_deep.txt)
    python rev_deep.py --steps check       # 1 min: confirms this script reproduces methods.py exactly
    python rev_deep.py --fast              # smoke test of every step with tiny settings (not for the paper)
    python rev_deep.py                     # full run; results -> results_deep/*.json
Steps: check, synth, scen, lam, transfer, loco, sex   (choose with --steps a,b,c)
"""
import argparse, os, json, time, itertools, warnings, numpy as np, torch, torch.nn as nn
from numpy.random import default_rng
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import pipeline as P, methods as M, rev_data as RD, rev_analyses as RA
warnings.filterwarnings("ignore")
print_ = print
def print(*a, **k): print_(*a, **k, flush=True)
r2f = P.point_biserial_r2; topk = RA.topk; tci = RA.tci; CART = RA.CART; SYN = RA.SYN

# ---------------------------------------------------------------- one trainer for the three single-cohort designs
def fit(kind, X, y=None, conf=None, seed=0, epochs=250, lam=5e-4, gamma=1.0, dev=M.DEVICE, Xeval=None):
    """Same models, initialisation order, optimiser and losses as methods.sel_ae_unsup / sel_persist / sel_cadaae.
    Returns |gate|, the loss history and (for dfs, cada) the latent of the training and of optional held-out samples.
    gamma = 0 switches the adversarial confounder term off (CADA-AE without confounder removal)."""
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    xt = torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev); D = X.shape[1]
    f32 = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)
    if kind in ("persist", "cada"): yt = f32(y)
    if kind == "cada": ct = f32(conf)
    gate = nn.Parameter(torch.ones(D, device=dev)); bce = nn.BCEWithLogitsLoss(); hist = []
    if kind == "persist":
        net = nn.Sequential(nn.Linear(D, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, 1)).to(dev)
        params = list(net.parameters()) + [gate]; enc = None
    else:
        enc = nn.Sequential(nn.Linear(D, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU()).to(dev)
        dec = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, D)).to(dev)
        params = list(enc.parameters()) + list(dec.parameters())
        if kind == "cada":
            dhead = nn.Linear(128, 1).to(dev); chead = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev)
            params += list(dhead.parameters()) + list(chead.parameters())
        params += [gate]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        if kind == "persist": loss = bce(net(xt * gate).squeeze(1), yt) + lam * gate.abs().sum()
        else:
            z = enc(xt * gate); loss = ((dec(z) - xt) ** 2).mean()
            if kind == "cada":
                loss = 1.0 * loss + 3.0 * bce(dhead(z).squeeze(1), yt) + gamma * bce(chead(M.GRL.apply(z, 1.0)).squeeze(1), ct)
            loss = loss + lam * gate.abs().sum()
        loss.backward(); opt.step(); hist.append(float(loss))
    out = dict(gate=gate.detach().abs().cpu().numpy(), loss=hist)
    if enc is not None:
        enc.eval()
        with torch.no_grad():
            out["z"] = enc(xt * gate).cpu().numpy()
            if Xeval is not None: out["z_eval"] = enc(f32((Xeval - mu) / sd) * gate).cpu().numpy()
    return out

def gate_stats(g):
    s = np.sort(g)[::-1]
    return dict(q05=float(np.quantile(g, .05)), median=float(np.median(g)), q95=float(np.quantile(g, .95)), max=float(g.max()),
                top100_mean=float(s[:100].mean()), gate_100th=float(s[99]), frac_below_half=float((g < .5).mean()))

def stability(gates):
    pans = [set(topk(g).tolist()) for g in gates]; pr = list(itertools.combinations(range(len(gates)), 2))
    return dict(jaccard_top100=float(np.mean([len(pans[a] & pans[b]) / len(pans[a] | pans[b]) for a, b in pr])),
                spearman_gates=float(np.mean([stats.spearmanr(gates[a], gates[b])[0] for a, b in pr])),
                genes_in_all_seeds=int(len(set.intersection(*pans))), genes_in_any_seed=int(len(set.union(*pans))))

def curve(h): return dict(first=h[0], at_quarter=h[len(h) // 4], at_half=h[len(h) // 2], last=h[-1], rel_change_last_10pct=float((h[-1] - h[int(.9 * len(h))]) / abs(h[int(.9 * len(h))])), history=h)
def minmax(a): return dict(mean=float(np.mean(a)), min=float(np.min(a)), max=float(np.max(a)), values=[float(v) for v in a])

# ---------------------------------------------------------------- steps
def step_check(a, D):
    """This script must reproduce methods.py (release v1.1.0) exactly before anything else is run."""
    d = D[CART[1]]; rng = default_rng(0); idx = rng.choice(d["X"].shape[1], 2000, replace=False); X, y = d["X"][:, idx], d["y"]
    conf = P.infer_sex(d["X"], d["genes"]); ok = {}
    ok["dfs"] = bool(np.allclose(fit("dfs", X, seed=1, epochs=30, dev=a.device)["gate"], M.sel_ae_unsup(X, seed=1, epochs=30, dev=a.device), atol=1e-6))
    ok["persist"] = bool(np.allclose(fit("persist", X, y, seed=1, epochs=30, dev=a.device)["gate"], M.sel_persist(X, y, seed=1, epochs=30, dev=a.device)[1], atol=1e-6))
    ok["cada"] = bool(np.allclose(fit("cada", X, y, conf, seed=1, epochs=30, dev=a.device)["gate"], M.sel_cadaae(X, y, conf, seed=1, epochs=30, dev=a.device)[1], atol=1e-6))
    print("  identical to methods.py:", ok)
    if not all(ok.values()): raise SystemExit("STOP: rev_deep.fit does not reproduce methods.py - do not use the results.")
    return ok

def _score(kind, X, y, conf, s, ep, dev, lam=5e-4): return fit(kind, X, y, conf, seed=s, epochs=ep, lam=lam, dev=dev)["gate"]

def step_synth(a, D):
    """Tables S1-S3 with replicate-level values and t-based intervals (same seeds and settings as release v1.1.0)."""
    d = D[CART[0]]; Xbg = d["X"][d["y"] == 0]; out = {}
    for ep in a.sens_epochs:
        A = {k: {} for k in ("dfs", "cada")}
        for fc in (0.5, 1.0, 1.5):
            res = {k: [] for k in A}
            for s in range(a.seeds):
                X, y, conf, tm, cm, f = RA.make_v2(Xbg, G=a.synthG, log2fc=fc, conf_amp=2.0, conf_corr=0.0, seed=s)
                for k in A: res[k].append(average_precision_score(tm, _score(k, X, y, conf, s, ep, a.device)))
            for k in A: A[k][fc] = dict(ci=tci(res[k]), values=res[k])
        B = {k: {} for k in ("dfs", "persist", "cada")}
        for cc in (0.0, 0.4, 0.8):
            au = {k: [] for k in B}; cn = {k: [] for k in B}
            for s in range(a.seeds):
                X, y, conf, tm, cm, f = RA.make_v2(Xbg, G=a.synthG, log2fc=1.0, conf_amp=3.0, conf_corr=cc, seed=s)
                for k in B:
                    g = _score(k, X, y, conf, s, ep, a.device); au[k].append(average_precision_score(tm, g)); cn[k].append(100 * cm[topk(g)].mean())
            for k in B: B[k][cc] = dict(auprc=tci(au[k]), contamination=tci(cn[k]), auprc_values=au[k], contamination_values=cn[k])
        out[ep] = dict(effect_sweep=A, confounding_sweep=B); print(f"  synth {ep} epochs done")
    return out

def step_scen(a, D):
    """Additional disease-signal scenarios for the deep selectors (Reviewer 1, Major 10)."""
    d = D[CART[0]]; Xbg = d["X"][d["y"] == 0]; out = {}
    for sc in ("fixed", "heterogeneous", "bidirectional", "correlated_programme"):
        res = {k: [] for k in ("dfs", "persist", "cada")}
        for s in range(a.seeds):
            X, y, tm, cm = RA.scenario(Xbg, sc, s, a.synthG); conf = RA.make_v2(Xbg, G=a.synthG, log2fc=0.0, conf_amp=2.0, conf_corr=0.0, seed=s)[2]
            for k in res: res[k].append(average_precision_score(tm, _score(k, X, y, conf, s, a.synth_epochs, a.device)))
        out[sc] = {k: dict(ci=tci(v), values=v) for k, v in res.items()}; print(f"  scenario {sc}:", {k: round(np.mean(v), 3) for k, v in res.items()})
    return out

def step_lam(a, D):
    """Sensitivity to the gate penalty, gate distributions and convergence (Reviewer 1, Major 11)."""
    d = D[CART[0]]; Xbg = d["X"][d["y"] == 0]; out = {"synthetic": {}, "real": {}}
    for lam in a.lams:
        res = {k: dict(auprc=[], contam=[], gates=[], curve=None) for k in ("dfs", "persist", "cada")}
        for s in range(a.seeds):
            X, y, conf, tm, cm, f = RA.make_v2(Xbg, G=a.synthG, log2fc=1.0, conf_amp=3.0, conf_corr=0.4, seed=s)
            for k in res:
                r = fit(k, X, y, conf, seed=s, epochs=a.synth_epochs, lam=lam, dev=a.device); g = r["gate"]
                res[k]["auprc"].append(average_precision_score(tm, g)); res[k]["contam"].append(100 * cm[topk(g)].mean()); res[k]["gates"].append(gate_stats(g))
                if s == 0: res[k]["curve"] = curve(r["loss"])
        out["synthetic"][lam] = {k: dict(auprc=tci(v["auprc"]), contamination=tci(v["contam"]), gate={q: float(np.mean([g[q] for g in v["gates"]])) for q in v["gates"][0]}, loss=v["curve"]) for k, v in res.items()}
        print(f"  lambda {lam} synthetic:", {k: round(v["auprc"][0], 3) for k, v in out["synthetic"][lam].items()})
    C = RA.common(D, CART)
    for key in CART:      # real data: gate distribution and convergence at the three penalties, one seed
        dd = C[key]; o = {}
        for lam in a.lams:
            o[lam] = {}
            for k in ("dfs", "cada"):
                r = fit(k, dd["X"], dd["y"], dd["male"], seed=0, epochs=a.epochs, lam=lam, dev=a.device)
                o[lam][k] = dict(gate=gate_stats(r["gate"]), loss=curve(r["loss"]), in_sample_dav=float(np.median(r2f(dd["X"], dd["y"])[topk(r["gate"])])))
        out["real"][key] = o; print(f"  lambda real {key} done")
    return out

def step_transfer(a, D):
    """Cross-cohort transfer with several seeds, ranking stability and model transfer (Reviewer 1, Major 5 and 11)."""
    out = {}; z = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-9)
    for tag, keys in (("cartilage", CART), ("synovium", SYN)):
        C = RA.common(D, keys); r2 = {k: r2f(C[k]["X"], C[k]["y"]) for k in keys}; Z = {k: z(C[k]["X"]) for k in keys}; res = {}
        kinds = ("dfs", "cada") if tag == "cartilage" else ("dfs",)
        for kind in kinds:
            ins, cr, mt, stab, curves = [[] for _ in range(a.real_seeds)], [[] for _ in range(a.real_seeds)], [[] for _ in range(a.real_seeds)], {}, {}
            for src in keys:
                dd = C[src]; gates = []
                for s in range(a.real_seeds):
                    r = fit(kind, dd["X"], dd["y"], dd.get("male"), seed=s, epochs=a.epochs, dev=a.device); g = r["gate"]; gates.append(g); idx = topk(g)
                    if s == 0: curves[src] = curve(r["loss"])
                    ins[s].append(float(np.median(r2[src][idx])))
                    for b in keys:
                        if b == src: continue
                        cr[s].append(float(np.median(r2[b][idx])))
                        m = LogisticRegression(max_iter=2000).fit(Z[src][:, idx], C[src]["y"]); mt[s].append(float(roc_auc_score(C[b]["y"], m.decision_function(Z[b][:, idx]))))
                stab[src] = stability(gates); print(f"  transfer {tag} {kind} {src} done")
            res[kind] = dict(in_sample=minmax([np.mean(v) for v in ins]), cross=minmax([np.mean(v) for v in cr]), model_transfer_auc=minmax([np.mean(v) for v in mt]), stability=stab, loss=curves)
        out[tag] = res
    return out

def step_loco(a, D):
    """Leave-one-cohort-out: DFS-AE on each source cohort, XC-CADA-AE with several seeds (Reviewer 1, Major 6, 8, 11)."""
    C = RA.common(D, CART); G = C[CART[0]]["X"].shape[1]; r2 = {k: r2f(C[k]["X"], C[k]["y"]) for k in CART}
    dav = lambda held, idx: float(np.median(r2[held][idx]))
    pm = np.array([np.mean([np.median(r2[k][i]) for k in CART]) for i in RA.rand_idx(G, 100, a.n_random)])     # same reference as Table S14
    gd = {k: [fit("dfs", C[k]["X"], seed=s, epochs=a.epochs, dev=a.device)["gate"] for s in range(a.real_seeds)] for k in CART}; print("  loco DFS-AE gates done")
    rows = {"DFS-AE_single": [], "XC-CADA-AE": [], "XC-CADA-AE-v2": []}; per = {m: {} for m in rows}
    for s in range(a.real_seeds):
        v = {m: [] for m in rows}
        for held in CART:
            tr = [k for k in CART if k != held]; coh = [(C[k]["X"], C[k]["y"]) for k in tr]
            for src in tr: v["DFS-AE_single"].append(dav(held, topk(gd[src][s])))
            v["XC-CADA-AE"].append(dav(held, M.train_xccada(coh, epochs=a.epochs // 2, seed=s, dev=a.device)[0]))
            g2 = np.mean([M.train_xccada2(coh, epochs=a.epochs, seed=3 * s + j, dev=a.device) for j in range(3)], 0); v["XC-CADA-AE-v2"].append(dav(held, topk(g2)))
        for m in rows: rows[m].append(float(np.mean(v[m]))); per[m][s] = v[m]
        print(f"  loco seed {s}:", {m: round(rows[m][-1], 3) for m in rows})
    out = {m: dict(**minmax(rows[m]), per_seed_per_fold=per[m], pct_random_below_mean=float((pm < np.mean(rows[m])).mean() * 100),
                   p_emp_mean=float((1 + (pm >= np.mean(rows[m])).sum()) / (len(pm) + 1))) for m in rows}
    out["random"] = RA.dist(pm); return out

def step_sex(a, D):
    """CADA-AE with recorded sex as the adversarial target; probe of the latent for the confounder, with and without the adversarial term (Reviewer 1, Major 12)."""
    C = RA.common(D, CART); sset = P.load_sexchr_set(); out = {"real": {}, "synthetic": {}}
    def probe(ztr, ttr, zte, tte):
        if len(set(ttr)) < 2 or len(set(tte)) < 2: return np.nan
        s_ = ztr.std(0) + 1e-9; m = LogisticRegression(max_iter=2000).fit((ztr - ztr.mean(0)) / s_, ttr)
        return roc_auc_score(tte, m.decision_function((zte - ztr.mean(0)) / s_))
    for key in CART:
        dd = C[key]; X, y, male, genes = dd["X"], dd["y"], dd["male"], dd["genes"]; rs = r2f(X, male); rd = r2f(X, y); o = {}
        for name, gamma in (("adversarial", 1.0), ("no_adversarial", 0.0)):
            sr, nc, dv, ps, pd_ = [], [], [], [], []
            for s in range(a.conf_seeds):
                g = fit("cada", X, y, male, seed=s, epochs=a.epochs, gamma=gamma, dev=a.device)["gate"]; idx = topk(g)
                sr.append(float(np.median(rs[idx]))); nc.append(int(sum(genes[i] in sset for i in idx))); dv.append(float(np.median(rd[idx])))
                strat = y * 2 + male; a_s, a_d = [], []
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, np.where(np.bincount(strat, minlength=4)[strat] >= 5, strat, y)):
                    r = fit("cada", X[tr], y[tr], male[tr], seed=s, epochs=a.epochs, gamma=gamma, dev=a.device, Xeval=X[te])
                    a_s.append(probe(r["z"], male[tr], r["z_eval"], male[te])); a_d.append(probe(r["z"], y[tr], r["z_eval"], y[te]))
                ps.append(float(np.nanmean(a_s))); pd_.append(float(np.nanmean(a_d)))
            o[name] = dict(sexR2_median=minmax(sr), n_sexchr=nc, dav_in_sample=minmax(dv), latent_probe_auc_sex=minmax(ps), latent_probe_auc_disease=minmax(pd_))
        out["real"][key] = o; print(f"  sex {key}:", {n: (round(v['latent_probe_auc_sex']['mean'], 3), v['n_sexchr']) for n, v in o.items()})
    d = D[CART[0]]; Xbg = d["X"][d["y"] == 0]
    for cc in (0.0, 0.4, 0.8):
        o = {}
        for name, gamma in (("adversarial", 1.0), ("no_adversarial", 0.0)):
            pc, cn = [], []
            for s in range(a.seeds):
                X, y, conf, tm, cm, f = RA.make_v2(Xbg, G=a.synthG, log2fc=1.0, conf_amp=3.0, conf_corr=cc, seed=s)
                cn.append(100 * cm[topk(fit("cada", X, y, conf, seed=s, epochs=a.synth_epochs, gamma=gamma, dev=a.device)["gate"])].mean()); aa = []
                for tr, te in StratifiedKFold(4, shuffle=True, random_state=s).split(X, y):
                    r = fit("cada", X[tr], y[tr], conf[tr], seed=s, epochs=a.synth_epochs, gamma=gamma, dev=a.device, Xeval=X[te]); aa.append(probe(r["z"], conf[tr], r["z_eval"], conf[te]))
                pc.append(float(np.nanmean(aa)))
            o[name] = dict(latent_probe_auc_confounder=tci(pc), contamination=tci(cn))
        out["synthetic"][cc] = o; print(f"  sex synthetic rho={cc}:", {n: round(v['latent_probe_auc_confounder'][0], 3) for n, v in o.items()})
    return out

STEPS = dict(check=step_check, synth=step_synth, scen=step_scen, lam=step_lam, transfer=step_transfer, loco=step_loco, sex=step_sex)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="check,synth,scen,lam,transfer,loco,sex")
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--real-seeds", dest="real_seeds", type=int, default=10)
    ap.add_argument("--conf-seeds", dest="conf_seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=500); ap.add_argument("--synth-epochs", dest="synth_epochs", type=int, default=250)
    ap.add_argument("--synthG", type=int, default=3000); ap.add_argument("--n-random", dest="n_random", type=int, default=10000)
    ap.add_argument("--device", default=M.DEVICE); ap.add_argument("--outdir", default="results_deep"); ap.add_argument("--fast", action="store_true")
    a = ap.parse_args(); a.sens_epochs = [80, 250, 500]; a.lams = [1e-4, 5e-4, 2e-3]
    if a.fast:
        a.seeds = 2; a.real_seeds = 2; a.conf_seeds = 1; a.epochs = 20; a.synth_epochs = 10; a.synthG = 500; a.n_random = 200; a.sens_epochs = [10]; a.lams = [1e-4, 2e-3]; a.outdir += "_fast"
    os.makedirs(a.outdir, exist_ok=True); D = RD.load_all()
    print(f"device={a.device} seeds={a.seeds} real_seeds={a.real_seeds} epochs={a.epochs} synth_epochs={a.synth_epochs} torch={torch.__version__}")
    for s in [x.strip() for x in a.steps.split(",")]:
        t0 = time.time(); print(f"\n== {s} =="); r = STEPS[s](a, D)
        json.dump(r, open(f"{a.outdir}/{s}.json", "w"), indent=1); print(f"== {s} done in {round(time.time() - t0)} s -> {a.outdir}/{s}.json")

if __name__ == "__main__":
    main()
