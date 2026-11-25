"""
Cross-participant test (H2: chimera-likeness differs between confirmed sleep and quiet wake).

Reads every results/<subject>_blocks.csv (from analyze_results.py) and results/<subject>_windows.csv.
  1. Exclusion rules from config.py, applied the same way to everyone:
       fewer than MIN_BLOCKS_PER_STATE confirmed-sleep or quiet-wake blocks, or more than
       MAX_SPIKE_FRACTION of windows spike-flagged -> excluded from the group test (still reported).
  2. Per participant: sleep and quiet-wake medians, difference, Mann-Whitney p, and the
     rank-biserial effect size r (-1..1; negative = lower in sleep).
  3. Group test on the TEST participants only (development participant reported separately):
       - sign test: how many participants show lower values in sleep?
       - mixed model: block value ~ state, random intercept per participant (statsmodels)
     repeated for the held-out participants alone (analyzed only after the settings were frozen).

Usage:  python group_analysis.py
Writes: results/group_participants.csv, results/group_summary.txt, results/fig_group.png
"""
import glob
import os
import warnings

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (DEVELOPMENT, HELD_OUT, MAX_SPIKE_FRACTION, MIN_BLOCKS_PER_STATE)
from sensitivity import FIG_COLOR, fig_color

METRICS = {"chimera_like": "Chimera-like windows (share per block)",
           "dynamic_patch": "Dynamic patch beyond fixed pattern (share)",
           "incoherent": "Incoherent windows (share per block)",
           "mean_coherence": "Mean local coherence (PLV)"}
ROLE_COLOR = {"development": "#888888", "seen test": "#2a78d6", "held-out": "#eb6834"}


def role(s):
    return "development" if s in DEVELOPMENT else "held-out" if s in HELD_OUT else "seen test"


def rank_biserial(s, w):
    u = mannwhitneyu(s, w).statistic
    return 2 * u / (len(s) * len(w)) - 1


def mixed_model(blocks, metric):
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return np.nan, np.nan, "statsmodels not installed"
    d = blocks[blocks.state.isin(["sleep", "quiet_wake"])].assign(
        sleep=lambda x: (x.state == "sleep").astype(float))
    if d.subject.nunique() < 2:
        return np.nan, np.nan, "needs >= 2 participants"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = smf.mixedlm(f"{metric} ~ sleep", d, groups=d["subject"]).fit()
    return fit.params["sleep"], fit.pvalues["sleep"], "ok"


def main():
    subjects = sorted(os.path.basename(f).split("_")[0] for f in glob.glob("results/*_blocks.csv"))
    per, all_blocks = [], []
    for s in subjects:
        b = pd.read_csv(f"results/{s}_blocks.csv").assign(subject=s)
        w = pd.read_csv(f"results/{s}_windows.csv", usecols=["spike", "state"])
        spike_frac = w.loc[w.state.isin(["sleep", "quiet_wake"]), "spike"].astype(bool).mean()
        n_sleep, n_wake = (b.state == "sleep").sum(), (b.state == "quiet_wake").sum()
        reasons = []
        if n_sleep < MIN_BLOCKS_PER_STATE: reasons.append(f"{n_sleep} sleep blocks")
        if n_wake < MIN_BLOCKS_PER_STATE: reasons.append(f"{n_wake} quiet-wake blocks")
        if spike_frac > MAX_SPIKE_FRACTION: reasons.append(f"{spike_frac:.0%} spike windows")
        row = dict(subject=s, role=role(s), n_sleep=n_sleep, n_wake=n_wake,
                   spike_fraction=round(spike_frac, 3), excluded="; ".join(reasons))
        for m in METRICS:
            sv, wv = b.loc[b.state == "sleep", m], b.loc[b.state == "quiet_wake", m]
            ok = len(sv) > 1 and len(wv) > 1
            row.update({f"{m}_sleep": sv.median(), f"{m}_wake": wv.median(),
                        f"{m}_diff": sv.mean() - wv.mean(),
                        f"{m}_r": rank_biserial(sv, wv) if ok else np.nan,
                        f"{m}_p": mannwhitneyu(sv, wv).pvalue if ok else np.nan})
        per.append(row)
        all_blocks.append(b)
    per = pd.DataFrame(per)
    blocks = pd.concat(all_blocks)
    per.to_csv("results/group_participants.csv", index=False)

    lines = ["Participants:"]
    for _, r in per.iterrows():
        lines.append(f"  {r.subject} ({r.role}): {r.n_sleep} sleep / {r.n_wake} quiet-wake blocks, "
                     f"{r.spike_fraction:.0%} spike windows" + (f"  -> EXCLUDED ({r.excluded})" if r.excluded else ""))
    groups = {"all test participants": per[(per.role != "development") & (per.excluded == "")].subject,
              "held-out only": per[(per.role == "held-out") & (per.excluded == "")].subject}
    for gname, subs in groups.items():
        lines.append(f"\n== {gname}: {', '.join(subs) if len(subs) else 'none yet'} ==")
        if len(subs) == 0:
            continue
        for m in METRICS:
            d = per[per.subject.isin(subs)]
            lower = int((d[f"{m}_diff"] < 0).sum()); n = int((d[f"{m}_diff"] != 0).sum())
            p_sign = binomtest(lower, n, 0.5).pvalue if n else np.nan
            beta, p_mm, status = mixed_model(blocks[blocks.subject.isin(subs)], m)
            lines.append(f"  {m:15s} lower in sleep for {lower}/{n} (sign test p = {p_sign:.3g}; "
                         f"smallest possible p with {n} = {2 * 0.5 ** n if n else np.nan:.3g}) | "
                         f"mixed model sleep effect {beta:+.3f}, p = {p_mm:.3g} ({status})")
    lines.append("\nNotes: development participant sub-01 is not in any group test. Mixed-model p-values "
                 "treat blocks as independent within a participant (approximately true; blocks are minutes apart).")
    open("results/group_summary.txt", "w").write("\n".join(lines))
    print("\n".join(lines))

    # figure: per-participant sleep - wake difference with block-level spread, one panel per metric
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    for ax, m in zip(axes, METRICS):
        for i, s in enumerate(per.subject):
            r = per[per.subject == s].iloc[0]
            b = blocks[blocks.subject == s]
            sv, wv = b.loc[b.state == "sleep", m].to_numpy(), b.loc[b.state == "quiet_wake", m].to_numpy()
            # bootstrap 95% interval of the mean difference
            rng = np.random.default_rng(0)
            boots = [rng.choice(sv, len(sv)).mean() - rng.choice(wv, len(wv)).mean() for _ in range(2000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            c = fig_color(s)
            ax.plot([lo, hi], [i, i], color=c, linewidth=2)
            ax.scatter([r[f"{m}_diff"]], [i], s=60, color=c if not r.excluded else "white",
                       edgecolors=c, linewidths=1.5, zorder=3)
        ax.axvline(0, color="#999999", linewidth=1)
        if per.subject.iloc[0] in DEVELOPMENT:   # separate the development participant
            ax.axhline(0.5, color="#bbbbbb", linewidth=0.8, linestyle=":")
        ax.set_yticks(range(len(per)), [f"{s}{' (excl.)' if e else ''}" for s, e in zip(per.subject, per.excluded)],
                      fontsize=8)
        ax.invert_yaxis()
        ax.set_title(METRICS[m], fontsize=9)
        ax.set_xlabel("Sleep − quiet wake (mean, 95% bootstrap CI)", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="x", color="#e5e5e5"); ax.set_axisbelow(True)
    for rname, c in FIG_COLOR.items():
        axes[0].plot([], [], color=c, linewidth=2, label=rname)
    axes[0].scatter([], [], s=60, color="white", edgecolors="#888888", linewidths=1.5, label="excluded")
    fig.legend(frameon=False, fontsize=9, loc="outside lower center", ncol=3)
    fig.suptitle("Sleep vs quiet wake, per participant (hollow = excluded by the a priori rules)", fontsize=11)
    plt.savefig("results/fig_group.png", dpi=150)


if __name__ == "__main__":
    main()
