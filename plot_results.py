import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main(csv_path="results/experiment_runs.csv", out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)

    # Optionnel : fusionne automatiquement naive_llm_runs.csv s'il existe et n'est pas déjà dans df
    naive_csv = os.path.join(os.path.dirname(csv_path) or ".", "naive_llm_runs.csv")
    if os.path.exists(naive_csv) and "naive_llm" not in df["policy"].unique():
        df_naive = pd.read_csv(naive_csv)
        df = pd.concat([df, df_naive], ignore_index=True)

    layouts = ["A", "B"]
    policy_order = ["fixed_baseline", "rule_tactician", "llm_two_layer", "naive_llm"]
    policies = [p for p in policy_order if p in df["policy"].unique()]
    if not policies:
        policies = sorted(df["policy"].unique())

    labels = {
        "fixed_baseline": "Fixed Baseline",
        "rule_tactician": "Rule Tactician",
        "llm_two_layer": "LLM Two-Layer",
        "naive_llm": "Naive LLM",
    }

    metrics = [
        ("completion_step", "Completion Step (lower is faster)"),
        ("formation_error", "Mean Formation Error (lower is tighter)"),
        ("min_clearance", "Min Edge Clearance (higher is safer)"),
        ("collisions", "Contact-Step Collisions (lower is fewer)"),
    ]

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 150,
    })

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    axes = axes.flatten()

    x = np.arange(len(layouts))
    group_width = 0.76
    width = group_width / max(len(policies), 1)

    for ax, (col, ylabel) in zip(axes, metrics):
        if col not in df.columns:
            ax.set_visible(False)
            continue

        for idx, pol in enumerate(policies):
            means, stds = [], []
            for lay in layouts:
                vals = df[(df["layout"] == lay) & (df["policy"] == pol)][col].dropna().to_numpy(dtype=float)
                means.append(np.mean(vals) if len(vals) else np.nan)
                stds.append(np.std(vals) if len(vals) else np.nan)

            offset = (idx - (len(policies) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                means,
                width=width,
                yerr=stds,
                capsize=4,
                label=labels.get(pol, pol),
                alpha=0.9,
            )

        ax.set_title(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Layout {l}" for l in layouts])
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        ncol=len(policies),
        frameon=False,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    png_path = os.path.join(out_dir, "harbor_comparison.png")
    pdf_path = os.path.join(out_dir, "harbor_comparison.pdf")
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved figures to {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()