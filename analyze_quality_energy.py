"""analyze_quality_energy.py -- energy to reach a fixed quality, with bootstrap 95% CIs.

TEXT: tokens needed to reach a target perplexity (from the training logs) x energy per token
      (from results/bench_train.csv, optimized impl, same batch/seq/fp16 as the real runs).
      Default target = the WORST final perplexity among the models, so every model can reach it.
HAR : cumulative epoch energy (from the per-epoch HAR log) until validation accuracy first reaches
      a target: (a) the worst model's best accuracy, (b) 90% of the best model's accuracy.

Text logs expected at  <results>/text/runs/<model>_full*/log.csv   (one folder per seed, e.g.
lstm_full, lstm_full_seed2, ...). They must contain the WHOLE curve (tokens_seen, val_ppl).

Usage:
  python analyze_quality_energy.py --results results \
      --har_csv results/vaishali_measurement_results/colab_har/har_train_all_models_5trials.csv
Outputs: results/energy_to_quality.csv, energy_vs_quality_text.png, energy_vs_quality_har.png
"""
import argparse
import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["lstm", "transformer", "cfc"]
rng = np.random.default_rng(0)


def tokens_to_target(df, target):
    """Tokens at which val_ppl first drops to `target` (log-interpolated between evals); NaN if never."""
    t, p = df.tokens_seen.values.astype(float), df.val_ppl.values.astype(float)
    hit = np.where(p <= target)[0]
    if len(hit) == 0:
        return np.nan
    i = hit[0]
    if i == 0:
        return t[0]
    frac = (np.log(p[i - 1]) - np.log(target)) / (np.log(p[i - 1]) - np.log(p[i]))
    return t[i - 1] + frac * (t[i] - t[i - 1])


def boot_mean(x, n=10000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    m = rng.choice(x, (n, len(x))).mean(axis=1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def boot_product(a, b, n=10000):
    """CI of mean(a) * mean(b), resampling each list independently."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan, np.nan, np.nan
    s = rng.choice(a, (n, len(a))).mean(axis=1) * rng.choice(b, (n, len(b))).mean(axis=1)
    return a.mean() * b.mean(), *np.percentile(s, [2.5, 97.5])


def text_part(res, target_override, rows):
    bt = pd.read_csv(os.path.join(res, "bench_train.csv"))
    bt = bt[bt.impl == "optimized"]
    logs = {}
    for m in MODELS:
        paths = sorted(glob.glob(os.path.join(res, "text", "runs", f"{m}_full*", "log.csv")))
        logs[m] = [pd.read_csv(p).sort_values("tokens_seen") for p in paths]
    have = [m for m in MODELS if logs[m]]
    missing = [m for m in MODELS if not logs[m]]
    if missing:
        print(f"[text] WARNING: no *_full log for {missing}; skipping them.")
    if not have:
        return
    finals = {m: np.mean([l.val_ppl.min() for l in logs[m]]) for m in have}
    target = target_override or max(finals.values())
    print(f"[text] final perplexity per model: { {k: round(v, 2) for k, v in finals.items()} } -> target {target:.2f}")
    for m in have:
        n_pts = [len(l) for l in logs[m]]
        if min(n_pts) < 5:
            print(f"[text] WARNING: {m} log has only {n_pts} rows; the curve is incomplete, results unreliable.")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in have:
        toks = [tokens_to_target(l, target) for l in logs[m]]
        b = bt[bt.model == m]
        for kind, col in [("net", "j_per_item_net"), ("gross", "j_per_item_gross")]:
            e, lo, hi = boot_product(toks, b[col].values)
            rows.append(dict(domain="text", target=f"ppl<={target:.2f}", model=m, energy_basis=kind, n_seeds=len(logs[m]),
                             n_trials=len(b), reached=int(np.sum(~np.isnan(toks))), tokens_or_epochs=np.nanmean(toks) if len(toks) else np.nan,
                             energy_kJ=e / 1e3, ci_lo_kJ=lo / 1e3, ci_hi_kJ=hi / 1e3))
        jt = b.j_per_item_net.mean()
        l0 = logs[m][0]
        ax.plot(l0.tokens_seen * jt / 1e3, l0.val_ppl, marker=".", label=m)
    ax.axhline(target, ls="--", c="gray", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("estimated training energy (kJ, net)"); ax.set_ylabel("validation perplexity")
    ax.set_title("Text: quality vs energy"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(res, "energy_vs_quality_text.png"), dpi=160); plt.close()


def har_part(res, har_csv, rows):
    h = pd.read_csv(har_csv)
    h["model"] = h.model.str.lower()
    h = h.sort_values(["model", "seed", "epoch"])
    best = h.groupby(["model", "seed"]).val_acc.max().groupby("model").mean()
    targets = {"worst-model-best": best.min(), "90pct-of-best": 0.9 * best.max()}
    print(f"[har] mean best val_acc per model: {best.round(4).to_dict()}")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for rule, tgt in targets.items():
        for m, hm in h.groupby("model"):
            vals = {"gross": [], "net": []}; eps = []
            for _, hs in hm.groupby("seed"):
                hit = np.where(hs.val_acc.values >= tgt)[0]
                if len(hit):
                    k = hit[0]
                    eps.append(hs.epoch.values[k])
                    vals["gross"].append(hs.epoch_energy_j_gross.values[:k + 1].sum())
                    vals["net"].append(hs.epoch_energy_j_net.values[:k + 1].sum())
            for kind in ("gross", "net"):
                e, lo, hi = boot_mean(vals[kind])
                rows.append(dict(domain="har", target=f"{rule} (val_acc>={tgt:.3f})", model=m, energy_basis=kind,
                                 n_seeds=hm.seed.nunique(), n_trials=np.nan, reached=len(vals[kind]),
                                 tokens_or_epochs=np.mean(eps) if eps else np.nan,
                                 energy_kJ=e / 1e3, ci_lo_kJ=lo / 1e3, ci_hi_kJ=hi / 1e3))
    for m, hm in h.groupby("model"):
        s0 = hm[hm.seed == hm.seed.min()]
        ax.plot(s0.epoch_energy_j_gross.cumsum() / 1e3, s0.val_acc, label=m)
    ax.set_xscale("log"); ax.set_xlabel("cumulative training energy (kJ, gross)"); ax.set_ylabel("validation accuracy")
    ax.set_title("HAR: quality vs energy"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(res, "energy_vs_quality_har.png"), dpi=160); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--har_csv", default=None)
    ap.add_argument("--target_ppl", type=float, default=None, help="override the text target perplexity")
    a = ap.parse_args()
    rows = []
    text_part(a.results, a.target_ppl, rows)
    if a.har_csv:
        har_part(a.results, a.har_csv, rows)
    out = pd.DataFrame(rows)
    path = os.path.join(a.results, "energy_to_quality.csv")
    out.to_csv(path, index=False)
    pd.set_option("display.width", 220)
    print(out.round(3).to_string(index=False))
    print(f"\nwrote {path}")
    print("CIs: with 1 seed the interval only reflects measurement trials; add seeds for a real CI.")


if __name__ == "__main__":
    main()