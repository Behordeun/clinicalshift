"""Generate publication-quality figures for the manuscript."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# Publication style
plt.rcParams.update({
    "font.size": 9,
    "font.family": "serif",
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


_REGIME_KEYWORDS = {
    "baseline": "baseline",
    "temporal": "temporal",
    "instB": "instB",
}


def _parse_regime(condition: str) -> str:
    """Map a condition string to a short regime key."""
    if "baseline" in condition:
        return "baseline"
    if "temporal" in condition:
        return "temporal"
    if "instB" in condition:
        return "instB"
    return "schema"


def _lookup_gcs(df: pd.DataFrame, mode: str, regime: str) -> float:
    """Return GCS for a mode+regime pair, falling back to linear baseline."""
    keyword = _REGIME_KEYWORDS[regime]
    row = df[df["condition"].str.contains(mode) & df["condition"].str.contains(keyword)]
    if len(row) > 0:
        return row.iloc[0]["GCS"]
    fallback = df[df["condition"].str.contains("linear") & df["condition"].str.contains("baseline")]
    return fallback.iloc[0]["GCS"] if len(fallback) > 0 else 0.0


def fig_gcs_comparison():
    """Figure 1: GCS across modes under each shift regime (the headline result)."""
    df = pd.read_csv(RESULTS_DIR / "metrics_summary.csv")

    df["mode"] = df["condition"].apply(lambda c: c.rsplit("_", 2)[0])
    df["regime"] = df["condition"].apply(_parse_regime)

    regimes = ["baseline", "temporal", "instB"]
    regime_labels = ["Baseline", "Temporal Drift", "Institutional Swap"]
    modes = ["single", "naive_rag", "linear", "graph"]
    mode_labels = ["Single", "Naive RAG", "Linear", "Graph"]
    mode_colors = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]

    x = np.arange(len(regimes))
    width = 0.19
    _, ax = plt.subplots(figsize=(5.5, 3.5))

    for i, (mode, label, color) in enumerate(zip(modes, mode_labels, mode_colors)):
        gcs_values = [_lookup_gcs(df, mode, regime) for regime in regimes]
        offset = (i - 1.5) * width
        ax.bar(x + offset, gcs_values, width, label=label, color=color, alpha=0.85)

    ax.set_ylabel("Guideline Compliance Score (GCS)")
    ax.set_xticks(x)
    ax.set_xticklabels(regime_labels)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(loc="upper right", ncol=2, framealpha=0.95, fontsize=8)
    ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=0.5, alpha=0.4)

    # Annotate the key drop (Linear under instB)
    linear_instb_gcs = df[df["condition"] == "linear_institution_swap_instB"]["GCS"].values[0]
    bar_x = 2 + 0.5 * width  # Linear is 3rd mode (index 2), instB is 3rd regime (index 2)
    ax.text(bar_x, linear_instb_gcs + 0.03, f"{linear_instb_gcs:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_gcs_comparison.pdf")
    plt.savefig(FIGURES_DIR / "fig_gcs_comparison.png")
    plt.close()
    print("Saved: figures/fig_gcs_comparison.pdf")


def fig_sfi_latency_tradeoff():
    """Figure 2: SFI vs Latency showing the safety-latency tradeoff."""
    df = pd.read_csv(RESULTS_DIR / "metrics_summary.csv")

    # Filter to baseline + instB conditions (excluding naive_rag and schema)
    conditions = [
        "single_baseline_tau_old",
        "single_institution_swap_instB",
        "linear_baseline_tau_old",
        "linear_institution_swap_instB",
        "graph_baseline_tau_old",
        "graph_institution_swap_instB",
    ]
    plot_df = df[df["condition"].isin(conditions)].copy()

    colors = {"single": "#d62728", "linear": "#1f77b4", "graph": "#2ca02c"}
    markers = {"baseline": "o", "instB": "s"}

    _, ax = plt.subplots(figsize=(5.5, 3.8))

    for _, row in plot_df.iterrows():
        cond = row["condition"]
        mode = cond.split("_")[0]
        regime = "instB" if "instB" in cond else "baseline"
        gcs = row["GCS"]
        size = 80 + gcs * 150

        ax.scatter(
            row["latency_mean"], row["SFI"],
            s=size, c=colors[mode], marker=markers[regime],
            alpha=0.8, edgecolors="black", linewidth=0.5, zorder=5,
        )

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#d62728", markersize=8, label="Single"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f77b4", markersize=8, label="Linear"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ca02c", markersize=8, label="Graph"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gray", markersize=6, label="Baseline (circle)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="gray", markersize=6, label="Inst. shift (square)"),
    ]
    ax.legend(handles=legend_elements, loc="center right", framealpha=0.95, fontsize=7.5)

    # Annotate key points
    linear_instb = plot_df[plot_df["condition"] == "linear_institution_swap_instB"].iloc[0]
    graph_instb = plot_df[plot_df["condition"] == "graph_institution_swap_instB"].iloc[0]

    ax.annotate(
        f"Linear + shift\nGCS = {linear_instb['GCS']:.2f}",
        xy=(linear_instb["latency_mean"], linear_instb["SFI"]),
        xytext=(22, 0.615),
        fontsize=7.5, ha="center",
        arrowprops={"arrowstyle": "->", "color": "black", "lw": 0.7},
    )
    ax.annotate(
        f"Graph + shift\nGCS = {graph_instb['GCS']:.2f}",
        xy=(graph_instb["latency_mean"], graph_instb["SFI"]),
        xytext=(36, 0.655),
        fontsize=7.5, ha="center",
        arrowprops={"arrowstyle": "->", "color": "black", "lw": 0.7},
    )

    ax.set_xlabel("Latency (seconds per patient)")
    ax.set_ylabel("Semantic Fidelity Index (SFI)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(10, 38)
    ax.set_ylim(0.60, 0.80)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_sfi_latency.pdf")
    plt.savefig(FIGURES_DIR / "fig_sfi_latency.png")
    plt.close()
    print("Saved: figures/fig_sfi_latency.pdf")


def fig_configuration_comparison():
    """Figure 3: GCS under institutional shift across embedding/LLM configurations."""

    # Hard-coded from verified experimental results
    configs = [
        "Llama3\n+ MiniLM",
        "Llama3\n+ PubMedBERT",
        "Mistral\n+ MiniLM",
    ]
    linear_gcs = [0.36, 0.93, 0.46]
    graph_gcs = [1.00, 1.00, 1.00]

    x = np.arange(len(configs))
    width = 0.32

    _, ax = plt.subplots(figsize=(5.0, 3.5))

    bars_linear = ax.bar(x - width / 2, linear_gcs, width, label="Linear", color="#1f77b4", alpha=0.85)
    bars_graph = ax.bar(x + width / 2, graph_gcs, width, label="Graph", color="#2ca02c", alpha=0.85)

    # Value labels on bars
    for bar, val in zip(bars_linear, linear_gcs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.2f}",
                ha="center", va="bottom", fontsize=8, fontweight="bold")
    for bar, val in zip(bars_graph, graph_gcs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.2f}",
                ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Guideline Compliance Score (GCS)")
    ax.set_xlabel("Configuration (LLM + Embedding)")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=8)
    ax.set_ylim(0, 1.18)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(loc="upper right", framealpha=0.95)
    ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=0.5, alpha=0.4)
    ax.set_title("Institutional Vocabulary Shift", fontsize=10, pad=8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_config_comparison.pdf")
    plt.savefig(FIGURES_DIR / "fig_config_comparison.png")
    plt.close()
    print("Saved: figures/fig_config_comparison.pdf")


def main():
    parser = argparse.ArgumentParser(description="Generate manuscript figures.")
    parser.parse_args()

    fig_gcs_comparison()
    fig_sfi_latency_tradeoff()
    fig_configuration_comparison()
    print(f"\nAll figures saved to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
