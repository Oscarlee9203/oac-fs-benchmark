"""Revised Figures 1-4 from results/*.json (rev_analyses.py) and, when present, results_deep/*.json (rev_deep.py).
Usage: python rev_figures.py [results_dir] [results_deep_dir] [out_dir]
Same visual system as figures.py of release v1.1.0: 170 mm wide, Okabe-Ito colours, one marker shape per method."""
import json, os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

W = 6.69; INK, MUTED, GRID = "#1a1a1a", "#555555", "#e4e4e0"
RC = {"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
      "legend.fontsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
      "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
      "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 600}
COL = {"DE": "#0072B2", "HV": "#E69F00", "PCA": "#56B4E9", "RFE": "#CC79A7", "ReliefF": "#882255", "DFS-AE": "#009E73", "CADA-AE": "#D55E00", "Random": "#4d4d4d"}
MK = {"DE": "o", "HV": "v", "PCA": "P", "RFE": "D", "ReliefF": "h", "DFS-AE": "^", "CADA-AE": "s", "Random": "X"}
NAME = {"DE": "Supervised DE", "HV": "High variance", "PCA": "PCA", "RFE": "RFE", "ReliefF": "ReliefF", "DFS-AE": "DFS-AE", "CADA-AE": "CADA-AE", "Random": "Random panels"}
G_IN, G_CROSS = "#cfcfca", "#2f2f2f"
SHORT = {"OA_cartilage_114007": "Cartilage\nOA #1", "OA_cartilage_117999": "Cartilage\nOA #2", "OA_cartilage_57218": "Cartilage\nOA #3", "OA_synovium_55235": "Synovium\nOA #1",
         "OA_synovium_55457": "Synovium\nOA #2", "RA_synovium_55235": "Synovium\nRA #1", "RA_synovium_55457": "Synovium\nRA #2", "AD_brain_5281": "Brain\nAD"}

def panel(ax, letter, title): ax.set_title(f"{letter}   {title}", loc="left", fontweight="bold", pad=6)
def load(d, n):
    p = os.path.join(d, n + ".json") if d else None; return json.load(open(p)) if p and os.path.exists(p) else None

def figure1(R, RD_, out):
    S, DS = load(R, "synth"), load(RD_, "synth"); C1 = dict(COL, PERSIST="#F0E442"); C1["PERSIST"] = "#6a3d9a"; M1 = dict(MK, PERSIST="*"); N1 = dict(NAME, PERSIST="PERSIST-style")
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.9)); ax = axs.ravel(); dots = (0, (1, 1.5)); null = 50 / 3000
    def line(a, xs, tr, k):
        m, lo, hi = (np.array([t[i] for t in tr]) for i in range(3)); lo = np.maximum(lo, 0)
        a.fill_between(xs, lo, hi, color=C1[k], alpha=.15, lw=0); a.plot(xs, m, color=C1[k], lw=1.3, marker=M1[k], ms=4.6 if k != "PERSIST" else 6.5, mec="white", mew=0.6, clip_on=False, zorder=3)
    fcs = [0.5, 1.0, 1.5]; E = S["effect_sweep_tCI"]; D250 = DS["250"]
    for k, src in (("Random", E["Random"]), ("PCA", E["PCA"]), ("HV", E["HighVar"]), ("DFS-AE", {f: v["ci"] for f, v in D250["effect_sweep"]["dfs"].items()}), ("ReliefF", E["ReliefF"]), ("RFE", E["RFE"]),
                   ("DE", E["SupervisedDE"]), ("CADA-AE", {f: v["ci"] for f, v in D250["effect_sweep"]["cada"].items()})):
        line(ax[0], fcs, [src[str(f)] for f in fcs], k)
    ax[0].axhline(null, color=MUTED, lw=0.8, ls=dots); panel(ax[0], "A", "Recovery of true genes"); ax[0].set_xlabel("Disease effect size (log2 fold-change)"); ax[0].set_ylabel("AUPRC against known truth"); ax[0].set_ylim(0, 1); ax[0].set_xticks(fcs)
    cs = [0.0, 0.4, 0.8]; CS = S["confounding_sweep"]; dk = {"DFS-AE": "dfs", "PERSIST": "persist", "CADA-AE": "cada"}; ck = {"DE": "SupervisedDE", "RFE": "RFE", "ReliefF": "ReliefF"}
    for k in ("DFS-AE", "ReliefF", "RFE", "PERSIST", "DE", "CADA-AE"):
        for a, q in ((ax[1], "auprc"), (ax[2], "contamination")):
            line(a, cs, [D250["confounding_sweep"][dk[k]][str(c)][q] if k in dk else CS[str(c)][q][ck[k]] for c in cs], k)
    ax[1].axhline(null, color=MUTED, lw=0.8, ls=dots); panel(ax[1], "B", "Recovery under confounding"); ax[1].set_xlabel("Disease–confounder correlation"); ax[1].set_ylabel("AUPRC against known truth"); ax[1].set_ylim(0, 1); ax[1].set_xticks(cs)
    panel(ax[2], "C", "Confounder contamination"); ax[2].set_xlabel("Disease–confounder correlation"); ax[2].set_ylabel("Confounder genes in top 100 (%)"); ax[2].set_ylim(0, 50); ax[2].set_xticks(cs)
    eps = ["80", "250", "500"]; xe = np.arange(3)
    for k in ("DFS-AE", "PERSIST", "DE", "CADA-AE"):
        line(ax[3], xe, [DS[e]["confounding_sweep"][dk[k]]["0.4"]["contamination"] if k in dk else CS["0.4"]["contamination"]["SupervisedDE"] for e in eps], k)
    panel(ax[3], "D", "Contamination vs training length"); ax[3].set_xlabel("Training epochs of the deep selectors (correlation 0.4)"); ax[3].set_ylabel("Confounder genes in top 100 (%)"); ax[3].set_ylim(0, 50); ax[3].set_xticks(xe); ax[3].set_xticklabels(eps); ax[3].set_xlim(-0.25, 2.25)
    h = [Line2D([], [], color=C1[k], lw=1.3, marker=M1[k], ms=4.6 if k != "PERSIST" else 6.5, mec="white", mew=0.6, label=N1[k]) for k in ("DE", "RFE", "ReliefF", "CADA-AE", "PERSIST", "DFS-AE", "HV", "PCA", "Random")]
    h.append(Line2D([], [], color=MUTED, lw=0.8, ls=dots, label="Random-ranking null"))
    fig.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), columnspacing=1.3, handletextpad=0.4, handlelength=1.8)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.875, bottom=0.085, hspace=0.5, wspace=0.22)
    return fig

def figure2(R, out):
    A, S = load(R, "auc"), load(R, "summaries"); keys = list(SHORT); x = np.arange(len(keys))
    fig, ax = plt.subplots(2, 1, figsize=(W, 4.7), gridspec_kw=dict(hspace=0.55))
    for i, k in enumerate(keys):
        v = A[k].get("grouped", A[k].get("ungrouped")); rd = v["random"]
        ax[0].errorbar(i, rd["mean"], yerr=[[rd["mean"] - rd["p2_5"]], [rd["p97_5"] - rd["mean"]]], fmt=MK["Random"], color=COL["Random"], ms=4.5, lw=1.0, capsize=2.5, zorder=2)
        ax[0].plot(i - 0.24, v["DE"], MK["DE"], color=COL["DE"], ms=4.8, zorder=3); ax[0].plot(i + 0.24, v["HV"], MK["HV"], color=COL["HV"], ms=4.8, zorder=3)
        z = S["in_sample"][k]["100"]
        ax[1].plot(i - 0.24, z["DE"]["median"], MK["DE"], color=COL["DE"], ms=4.8); ax[1].plot(i + 0.24, z["HV"]["median"], MK["HV"], color=COL["HV"], ms=4.8)
        ax[1].plot(i, z["Random"]["median"], MK["Random"], color=COL["Random"], ms=4.5)
    for a in ax: a.set_xticks(x); a.set_xticklabels([SHORT[k] for k in keys], fontsize=7); a.set_xlim(-0.6, len(keys) - 0.4)
    ax[0].set_ylim(0.5, 1.03); ax[0].set_ylabel("Cross-validated AUC"); ax[1].set_ylim(-0.03, 1.0); ax[1].set_ylabel("In-sample DAV (median r²)")
    panel(ax[0], "A", "Accuracy: random panels reach a mean AUC of 0.80–1.00"); panel(ax[1], "B", "DAV separates selected from random panels")
    h = [Line2D([], [], marker=MK[m], color=COL[m], ls="", ms=4.8, label=NAME[m]) for m in ("DE", "HV")] + [Line2D([], [], marker=MK["Random"], color=COL["Random"], ls="-", lw=1, ms=4.5, label="Random panels: mean, 2.5–97.5th pct (A)")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03), handletextpad=0.4, columnspacing=1.6)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.95, bottom=0.11)
    return fig

def figure3(R, RD_, out):
    T, MT, SH, DP = load(R, "transfer_ref"), load(R, "modeltransfer"), load(R, "splithalf"), load(RD_, "transfer")
    fig = plt.figure(figsize=(W, 5.3)); gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.2, left=0.075, right=0.995, top=0.95, bottom=0.17); ax = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    for a, tag, letter, ttl in ((ax[0], "cartilage", "A", "Cartilage: three cohorts, three platforms"), (ax[1], "synovium", "B", "Synovium: two cohorts, one platform")):
        meth = [("DE", T[tag]["methods"]["DE"]), ("HV", T[tag]["methods"]["HV"]), ("PCA", T[tag]["methods"]["PCA"]), ("RFE", T[tag]["methods"]["RFE"]), ("ReliefF", T[tag]["methods"]["ReliefF"])]
        if DP and tag in DP:
            for k, lab in (("dfs", "DFS-AE"), ("cada", "CADA-AE")):
                if k in DP[tag]: meth.append((lab, dict(in_sample=DP[tag][k]["in_sample"]["mean"], cross=DP[tag][k]["cross"]["mean"])))
        for i, (m, v) in enumerate(meth):
            a.bar(i - 0.19, v["in_sample"], 0.36, color=G_IN, edgecolor=COL[m], lw=0.9); a.bar(i + 0.19, v["cross"], 0.36, color=G_CROSS, edgecolor=COL[m], lw=0.9)
        rd = T[tag]["random"]; a.axhspan(rd["p2_5"], rd["p97_5"], color="#f0a04b", alpha=0.35, lw=0, zorder=0); a.axhline(rd["mean"], color="#b35806", lw=0.9, ls=(0, (3, 2)))
        a.set_xticks(range(len(meth))); a.set_xticklabels([{"DE": "DE", "HV": "High\nvar.", "DFS-AE": "DFS-\nAE", "CADA-AE": "CADA-\nAE"}.get(m, NAME[m]) for m, _ in meth], fontsize=7); a.set_ylabel("DAV (median r²)"); a.set_ylim(0, 0.85); panel(a, letter, ttl)
    h = [Patch(fc=G_IN, ec=MUTED, label="In-sample"), Patch(fc=G_CROSS, ec=MUTED, label="Cross-cohort"), Line2D([], [], color="#b35806", lw=0.9, ls=(0, (3, 2)), label="Random panels: mean"), Patch(fc="#f0a04b", alpha=0.35, label="2.5–97.5th pct")]
    ax[0].legend(handles=h, loc="upper left", bbox_to_anchor=(0.2, 1.02), handlelength=1.4, borderaxespad=0.2)
    a = ax[2]; xs = []; lab = []
    for j, tag in enumerate(("cartilage", "synovium")):
        mm = MT[tag]["mean"]
        for i, m in enumerate(("DE", "HV", "PCA", "Random")):
            xx = j * 5.6 + i * 1.25; xs.append(xx); lab.append({"DE": "DE", "HV": "High\nvar.", "PCA": "PCA", "Random": "Random"}[m])
            a.plot([xx, xx], [mm[m]["transfer_auc"], mm[m]["refit_auc"]], color="#b0b0ab", lw=1.0, zorder=1)
            a.plot(xx, mm[m]["refit_auc"], MK[m], mfc="white", mec=COL[m], mew=1.1, ms=5.2, zorder=3); a.plot(xx, mm[m]["transfer_auc"], MK[m], color=COL[m], ms=5.2, zorder=3)
        a.text(j * 5.6 + 1.875, 1.06, tag.capitalize(), ha="center", va="bottom", fontsize=7.5, color=MUTED)
    a.axhline(0.5, color=MUTED, lw=0.6, ls=":"); a.set_xticks(xs); a.set_xticklabels(lab, fontsize=7); a.set_ylim(0.42, 1.12); a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); a.set_xlim(-0.8, 10.2); a.set_ylabel("AUC in destination cohort")
    a.legend(handles=[Line2D([], [], marker="o", mfc="white", mec=INK, mew=1.1, ls="", ms=5, label="Classifier re-fitted in destination"), Line2D([], [], marker="o", color=INK, ls="", ms=5, label="Classifier trained in source (model transfer)")], loc="upper left", bbox_to_anchor=(-0.02, -0.2), handletextpad=0.3)
    panel(a, "C", "Re-fitting hides weak model transfer")
    a = ax[3]; ck = ["OA_cartilage_114007", "OA_cartilage_117999", "OA_cartilage_57218"]
    for i, k in enumerate(ck):
        v = SH[k].get("participant_level", SH[k]["class_stratified"]); d = v["dav"]; r = v["random"]
        a.bar(i, d[0], 0.55, color="#8f8f8a", yerr=[[d[0] - d[1]], [d[2] - d[0]]], error_kw=dict(lw=0.9, capsize=2.5, ecolor=INK)); a.plot([i - 0.33, i + 0.33], [r[0], r[0]], color="#b35806", lw=1.6)
    cr = T["cartilage"]["methods"]["DE"]["cross"]; a.bar(3.3, cr, 0.55, color=G_CROSS); a.plot([3.3 - 0.33, 3.3 + 0.33], [T["cartilage"]["random"]["mean"]] * 2, color="#b35806", lw=1.6)
    a.set_xticks([0, 1, 2, 3.3]); a.set_xticklabels(["Cartilage\nOA #1", "Cartilage\nOA #2", "Cartilage\nOA #3", "Cross-\ncohort"], fontsize=7); a.set_ylabel("Held-out DAV, supervised DE"); a.set_ylim(0, 0.68)
    a.legend(handles=[Patch(fc="#8f8f8a", label="Other half of the same cohort (40 splits, 95% CI)"), Patch(fc=G_CROSS, label="Other cohorts"), Line2D([], [], color="#b35806", lw=1.6, label="Random panels, same samples")], loc="upper left", bbox_to_anchor=(-0.02, -0.2), handlelength=1.4)
    panel(a, "D", "Split-half control")
    return fig

def figure4(R, RD_, out):
    L, DL = load(R, "loco"), load(RD_, "loco"); x_ = L["by_summary"]["median"]; me = x_["methods"]; rd = x_["random"]
    fig, a = plt.subplots(figsize=(W, 3.1)); fig.subplots_adjust(left=0.075, right=0.995, top=0.9, bottom=0.15); SHP = {"114007": "o", "117999": "s", "57218": "^"}; CG = {"single": "#0072B2", "two": "#D55E00"}
    rows = [("Supervised\nDE", "DE_single", "single"), ("High\nvariance", "HighVar_single", "single"), ("RFE", "RFE_single", "single"), ("ReliefF", "ReliefF_single", "single"),
            ("DFS-AE", None, "single"), ("Consensus\nDE", "ConsensusDE", "two"), ("Same-sign\nconsensus", "ConsensusDE_direction", "two"), ("Pooled\nDE", "PooledDE", "two"), ("Stouffer\nmeta", "MetaStouffer", "two"),
            ("XC-\nCADA-AE", None, "two"), ("XC-CADA-\nAE v2", None, "two")]
    deep = {"DFS-AE": ("DFS-AE_single", 0.030), "XC-\nCADA-AE": ("XC-CADA-AE", 0.052), "XC-CADA-\nAE v2": ("XC-CADA-AE-v2", 0.038)}; pos = []; note = False
    a.axhspan(rd["p2_5"], rd["p97_5"], color="#c9c9c4", alpha=0.6, lw=0, zorder=0); a.axhline(rd["mean"], color=MUTED, lw=0.8, ls=":")
    for i, (lab, key, grp) in enumerate(rows):
        xx = i + (0.6 if grp == "two" else 0); pos.append(xx)
        if key:
            v = me[key]; held = [l.split("->")[-1].strip("_") for l in L["per_fold_labels"][key]]
            off = np.linspace(-0.2, 0.2, len(held))
            for o, h_, val in zip(off, held, v["per_fold"]): a.plot(xx + o, val, SHP[h_], color="#6b6b6b", ms=3.8, mew=0, zorder=2)
            a.plot([xx - 0.32, xx + 0.32], [v["mean"]] * 2, color=CG[grp], lw=2.2, zorder=3)
        else:
            dk, orig = deep[lab]
            if DL: a.errorbar(xx, DL[dk]["mean"], yerr=[[DL[dk]["mean"] - DL[dk]["min"]], [DL[dk]["max"] - DL[dk]["mean"]]], fmt="_", color=CG[grp], ms=14, mew=2.2, lw=0.9, capsize=2.5, ecolor="#6b6b6b", zorder=3)
            else: a.plot(xx, orig, "D", mfc="white", mec=CG[grp], mew=1.1, ms=4.6, zorder=3); note = True
    a.set_xticks(pos); a.set_xticklabels([r[0] for r in rows], fontsize=7); a.set_ylabel("DAV in held-out cohort"); a.set_ylim(0, 0.31); a.set_xlim(-0.6, pos[-1] + 0.6)
    a.text(2.0, 0.322, "Selected in one training cohort", ha="center", color=CG["single"], fontsize=7.5); a.text(8.1, 0.322, "Selected from both training cohorts", ha="center", color=CG["two"], fontsize=7.5)
    h = [Line2D([], [], marker=SHP[k], color="#6b6b6b", ls="", ms=4, label=f"Held-out {n}") for k, n in (("114007", "Cartilage OA #1"), ("117999", "#2"), ("57218", "#3"))]
    h += [Line2D([], [], color=INK, lw=2.2, label="Mean"), Patch(fc="#c9c9c4", alpha=0.6, label="Random panels, 2.5–97.5th pct (dotted: mean)")]
    if note: h.append(Line2D([], [], marker="D", mfc="white", mec=INK, mew=1.1, ls="", ms=4.6, label="Deep selector, original single run"))
    elif DL: h.append(Line2D([], [], marker="_", color=INK, ls="", ms=10, mew=2.2, label="Deep selector: mean and range over seeds"))
    a.legend(handles=h, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.0), columnspacing=1.2, handletextpad=0.4, borderaxespad=0.1)
    return fig

def make_all(R="results", RD_="results_deep", out="."):
    plt.rcParams.update(RC); figs = {}
    for name, f in (("Figure1", lambda: figure1(R, RD_, out)), ("Figure2", lambda: figure2(R, out)), ("Figure3", lambda: figure3(R, RD_, out)), ("Figure4", lambda: figure4(R, RD_, out))):
        fig = f(); fig.savefig(os.path.join(out, name + ".png"), bbox_inches="tight", pad_inches=0.03, facecolor="white"); figs[name] = fig
    return figs

if __name__ == "__main__":
    a = sys.argv[1:] + [None] * 3; make_all(a[0] or "results", a[1] or "results_deep", a[2] or "."); print("Figure1.png to Figure4.png written")
