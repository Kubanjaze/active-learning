import sys
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import argparse, os, warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestClassifier
RDLogger.DisableLog("rdApp.*")

FAMILY_COLORS = {"benz": "#4C72B0", "naph": "#DD8452", "ind": "#55A868",
                 "quin": "#C44E52", "pyr": "#8172B2", "bzim": "#937860", "other": "#808080"}

def load_compounds(path, threshold=7.0):
    df = pd.read_csv(path)
    records, n_bad = [], 0
    for _, row in df.iterrows():
        mol = Chem.MolFromSmiles(str(row["smiles"]))
        if mol is None: n_bad += 1; continue
        try:
            pic50 = float(row["pic50"])
        except (KeyError, ValueError):
            continue
        if np.isnan(pic50): continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048, useChirality=True)
        fam = str(row["compound_name"]).split("_")[0]
        records.append({"compound_name": str(row["compound_name"]),
                        "family": fam if fam in FAMILY_COLORS else "other",
                        "active": int(pic50 >= threshold), "fp": list(fp)})
    print(f"  {len(records)} valid ({n_bad} skipped)")
    return pd.DataFrame(records)

def run_active_learning(X, y, initial_size, n_iterations, seed=42):
    rng = np.random.default_rng(seed)
    all_idx = np.arange(len(y))
    labeled = list(rng.choice(all_idx, size=initial_size, replace=False))
    pool = list(set(all_idx) - set(labeled))

    results = []
    # Record initial state
    results.append({"step": 0, "n_labeled": len(labeled),
                    "actives_found": y[labeled].sum(), "selected": None})

    for step in range(1, n_iterations + 1):
        if not pool: break
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X[labeled], y[labeled])
        proba_all = rf.predict_proba(X[pool])
        if 1 in rf.classes_:
            class_idx = list(rf.classes_).index(1)
            pool_proba = proba_all[:, class_idx]
        else:
            pool_proba = np.zeros(len(pool))  # no positives in training — no info
        uncertainty = np.abs(pool_proba - 0.5)
        most_uncertain_local = np.argmin(uncertainty)
        selected_global = pool[most_uncertain_local]
        labeled.append(selected_global)
        pool.pop(most_uncertain_local)
        results.append({"step": step, "n_labeled": len(labeled),
                        "actives_found": y[labeled].sum(), "selected": selected_global})

    return pd.DataFrame(results)

def run_random_baseline(y, initial_size, n_iterations, seed=42, n_repeats=50):
    rng = np.random.default_rng(seed)
    all_idx = np.arange(len(y))
    all_runs = []
    for _ in range(n_repeats):
        perm = rng.permutation(all_idx)
        labeled = list(perm[:initial_size])
        pool = list(perm[initial_size:])
        run = [y[labeled].sum()]
        for i in range(1, n_iterations + 1):
            if not pool: break
            labeled.append(pool.pop(0))
            run.append(y[labeled].sum())
        all_runs.append(run)
    return np.array(all_runs).mean(axis=0)

def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--threshold", type=float, default=7.0)
    parser.add_argument("--initial", type=int, default=5, help="Initial labeled set size")
    parser.add_argument("--iterations", type=int, default=15, help="Number of AL iterations")
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\nLoading: {args.input}")
    df = load_compounds(args.input, args.threshold)
    X = np.array(df["fp"].tolist(), dtype=float)
    y = df["active"].values

    print(f"  Actives: {y.sum()}/{len(y)}")
    print("Running active learning loop...")
    al_df = run_active_learning(X, y, args.initial, args.iterations)
    random_baseline = run_random_baseline(y, args.initial, args.iterations)

    al_df["random_baseline"] = random_baseline
    al_df.to_csv(os.path.join(args.output_dir, "al_results.csv"), index=False)
    print(f"Saved: {args.output_dir}/al_results.csv")

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    steps = al_df["step"].values
    ax.plot(steps, al_df["actives_found"].values, "o-", color="#4C72B0", lw=2.5,
            label="Uncertainty sampling", markersize=6)
    ax.plot(steps, random_baseline, "--", color="#808080", lw=1.5, label="Random baseline (mean of 50)")
    ax.set_xlabel("Labeling iterations", fontsize=11)
    ax.set_ylabel("Cumulative actives found", fontsize=11)
    ax.set_title("Active Learning: Uncertainty Sampling vs Random", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "al_curve.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {args.output_dir}/al_curve.png")

    print(f"\n--- Active Learning Results ---")
    print(f"  Initial: {args.initial} compounds, {y[list(range(args.initial))].sum()} actives")
    final = al_df.iloc[-1]
    print(f"  After {args.iterations} iterations: {final['actives_found']:.0f} actives found")
    print(f"  Random baseline: {random_baseline[-1]:.1f} actives expected")
    print(f"  AL advantage: +{final['actives_found']-random_baseline[-1]:.1f} actives")
    print("\nDone.")

if __name__ == "__main__":
    main()
