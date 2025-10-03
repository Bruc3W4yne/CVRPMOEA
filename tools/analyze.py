# tools/analyze.py
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

RESULTS = Path("results")
SRC = RESULTS / "summary_clean.csv"
OUT_AGG = RESULTS / "agg_summary.csv"

def add_set_label(row):
    key = (int(row["PopSize"]), int(row["Generations"]))
    return { (60,150):"SetA", (80,200):"SetB", (100,300):"SetC" }.get(key, f"{key}")

def main():
    if not SRC.exists():
        raise SystemExit(f"Missing {SRC}. Make sure results/summary_clean.csv exists.")

    df = pd.read_csv(SRC)
    # Ensure dtypes are sane
    int_cols = ["PopSize","Generations","Runs","seed","front_size"]
    for c in int_cols:
        if c in df.columns:
            df[c] = df[c].astype(int)
    for c in ["time_s","hv"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Some logs use "#evals" – normalize the column name
    if "#evals" in df.columns:
        df.rename(columns={"#evals":"evals"}, inplace=True)
    if "evals" not in df.columns:
        df["evals"] = np.nan  # fallback if missing

    # Label parameter set (SetA/SetB/SetC)
    df["Set"] = df.apply(add_set_label, axis=1)

    # -------- Aggregate tables (mean ± std over seeds) --------
    gcols = ["Algorithm","Instance","Set","PopSize","Generations"]
    agg = (
        df.groupby(gcols)
          .agg(seeds=("seed","nunique"),
               hv_mean=("hv","mean"),     hv_std=("hv","std"),
               front_mean=("front_size","mean"), front_std=("front_size","std"),
               time_mean=("time_s","mean"), time_std=("time_s","std"),
               evals_mean=("evals","mean"), evals_std=("evals","std"))
          .reset_index()
          .sort_values(["Instance","Set","Algorithm"])
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    agg.to_csv(OUT_AGG, index=False)
    print(f"Wrote {OUT_AGG}")

    # -------- Plots (simple & quick) --------
    # 1) HV boxplots per (Instance, Set) comparing algorithms
    hv_dir = RESULTS / "plots" / "hv_boxplots"
    hv_dir.mkdir(parents=True, exist_ok=True)
    for inst in sorted(df["Instance"].unique()):
        for s in ["SetA","SetB","SetC"]:
            sub = df[(df["Instance"]==inst) & (df["Set"]==s)]
            if sub.empty: 
                continue
            data = [sub[sub["Algorithm"]==algo]["hv"].dropna().values 
                    for algo in ["nsga2","spea2"] if algo in sub["Algorithm"].unique()]
            labels = [algo.upper() for algo in ["nsga2","spea2"] if algo in sub["Algorithm"].unique()]
            if len(data) < 1: 
                continue
            plt.figure()
            plt.boxplot(data, labels=labels, showfliers=False)
            plt.title(f"HV by Algorithm — {inst} / {s}")
            plt.ylabel("Hypervolume (higher is better)")
            plt.tight_layout()
            out = hv_dir / f"hv_{inst}_{s}.png"
            plt.savefig(out, dpi=150)
            plt.close()
            print(f"Wrote {out}")

    # 2) Runtime bar charts (mean ± std) per (Instance, Set)
    rt_dir = RESULTS / "plots" / "runtime_bars"
    rt_dir.mkdir(parents=True, exist_ok=True)
    for (inst, s), g in agg.groupby(["Instance","Set"]):
        if g.empty: 
            continue
        order = ["nsga2","spea2"]
        g = g.set_index("Algorithm").reindex(order).dropna(subset=["time_mean"])
        if g.empty:
            continue
        x = np.arange(len(g))
        plt.figure()
        plt.bar(x, g["time_mean"].values, yerr=g["time_std"].values, capsize=4)
        plt.xticks(x, [a.upper() for a in g.index.tolist()])
        plt.ylabel("Runtime (s)")
        plt.title(f"Runtime — {inst} / {s} (mean ± std)")
        plt.tight_layout()
        out = rt_dir / f"runtime_{inst}_{s}.png"
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"Wrote {out}")

    # 3) Front size boxplots (diversity proxy)
    fs_dir = RESULTS / "plots" / "frontsize_boxplots"
    fs_dir.mkdir(parents=True, exist_ok=True)
    for inst in sorted(df["Instance"].unique()):
        for s in ["SetA","SetB","SetC"]:
            sub = df[(df["Instance"]==inst) & (df["Set"]==s)]
            if sub.empty: 
                continue
            data = [sub[sub["Algorithm"]==algo]["front_size"].dropna().values 
                    for algo in ["nsga2","spea2"] if algo in sub["Algorithm"].unique()]
            labels = [algo.upper() for algo in ["nsga2","spea2"] if algo in sub["Algorithm"].unique()]
            if len(data) < 1: 
                continue
            plt.figure()
            plt.boxplot(data, labels=labels, showfliers=False)
            plt.title(f"Front size by Algorithm — {inst} / {s}")
            plt.ylabel("Pareto front size (higher ≠ always better)")
            plt.tight_layout()
            out = fs_dir / f"frontsize_{inst}_{s}.png"
            plt.savefig(out, dpi=150)
            plt.close()
            print(f"Wrote {out}")

if __name__ == "__main__":
    main()
