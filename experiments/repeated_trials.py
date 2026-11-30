from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from data.data_loader import load, load_embeddings
from experiments.common import control_cost, control_regret, setup
from router import REFERENCE
from experiments.single_models import model_table

RESULTS_DIR = Path(__file__).parent.parent / "results" / "repeated_trials"
SEEDS = range(100)
LABELLED = [REFERENCE, "gpt-5", "qwen3-235b-a22b-2507", "deepseek-v3-0324"]

def trials() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every seed on both sides: one row per seed, target and method, for regret control and for cost control."""
    data = load()
    embeddings = load_embeddings(data.queries["prompt"].tolist())
    regret, cost = [], []
    for seed in SEEDS:
        parts = setup(data, embeddings, seed)
        regret.extend(control_regret(data, seed, *parts))
        cost.extend(control_cost(data, seed, *parts))
        print(f"seed {seed} done")
    return pd.DataFrame(regret), pd.DataFrame(cost)

def summary(table: pd.DataFrame, target: str, measured: pd.Series, levels: list[float]) -> pd.DataFrame:
    """Number of splits where the measured value is over its target, per method, at the given target levels."""
    table = table.assign(over_target=measured > table[target])
    table = table[table[target].isin(levels)]
    return table.pivot_table(index=target, columns="method", values="over_target", aggfunc="sum").astype(int).reset_index()

def delivered(table: pd.DataFrame, target: str, levels: list[float]) -> pd.DataFrame:
    """Mean accuracy, share of queries sent to the reference and dollar cost (share of always using the reference) of the LTT router over the splits, at the given target levels."""
    means = table[(table["method"] == "ltt") & table[target].isin(levels)].groupby(target)[["accuracy", "routed", "saving"]].mean()
    return pd.DataFrame({"accuracy": means["accuracy"], "to_reference": 1 - means["routed"], "dollar_cost": 1 - means["saving"]}).reset_index()

def plot_tradeoff(regret: pd.DataFrame, singles: pd.DataFrame, path: Path) -> None:
    """Accuracy against cost: the LTT router (one point per alpha, mean over the splits) and every single model."""
    router = regret[regret["method"] == "ltt"].groupby("alpha")[["saving", "accuracy"]].mean()
    reference_cost = singles.set_index("model").loc[REFERENCE, "mean_cost"]
    plt.figure(figsize=(7.5, 5.2))
    plt.plot(100 * (1 - router["saving"]), 100 * router["accuracy"], "o-", color="#2a78d6", linewidth=2, markersize=4, label="Router with LTT (one point per target α)")
    for alpha in [0.05, 0.10, 0.15, 0.20]:
        plt.annotate(f"α = {alpha:.2f}", (100 * (1 - router["saving"][alpha]), 100 * router["accuracy"][alpha]), textcoords="offset points", xytext=(8, -12), fontsize=8, color="#2a78d6")
    plt.scatter(100 * singles["mean_cost"] / reference_cost, 100 * singles["accuracy"], color="#52514e", s=22, zorder=3, label="Single models")
    for _, row in singles[singles["model"].isin(LABELLED)].iterrows():
        plt.annotate(row["model"], (100 * row["mean_cost"] / reference_cost, 100 * row["accuracy"]), textcoords="offset points", xytext=(6, -10), fontsize=7.5, color="#52514e")
    plt.xlabel(f"Cost (% of always using {REFERENCE})")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy against cost")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()

def panel_regret(ax, regret: pd.DataFrame) -> None:
    """Control regret: mean cost of the LTT router against the regret target alpha."""
    saving = regret[regret["method"] == "ltt"].groupby("alpha")["saving"].mean()
    ax.plot(saving.index, 100 * (1 - saving), "o-", color="#2a78d6", linewidth=2, markersize=4, label="Router with LTT")
    ax.plot([0, saving.index[0]], [100, 100 * (1 - saving.iloc[0])], "--", color="#2a78d6", linewidth=1.5)
    ax.plot(0, 100, "o", color="#52514e", markersize=5, label=f"Always {REFERENCE}")
    ax.set_xlabel("Regret target α (fixed)")
    ax.set_ylabel(f"Cost (% of always using {REFERENCE})")
    ax.set_title("Control regret, minimise cost")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(alpha=0.3)

def panel_cost(ax, cost: pd.DataFrame, reference_accuracy: float) -> None:
    """Control cost: mean accuracy of the LTT router against the budget on the share of queries sent to the reference."""
    accuracy = cost[cost["method"] == "ltt"].groupby("budget")["accuracy"].mean()
    ax.plot(100 * accuracy.index, 100 * accuracy, "s-", color="#bb2018", linewidth=2, markersize=4, label="Router with LTT")
    ax.plot([100 * accuracy.index[-1], 100], [100 * accuracy.iloc[-1], 100 * reference_accuracy], "--", color="#bb2018", linewidth=1.5)
    ax.plot(100, 100 * reference_accuracy, "o", color="#52514e", markersize=5, label=f"Always {REFERENCE}")
    ax.set_xlabel(f"Budget: share of queries sent to {REFERENCE}, % (fixed)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Control cost, maximise accuracy")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

def plot_control(regret: pd.DataFrame, cost: pd.DataFrame, reference_accuracy: float, path: Path) -> None:
    """What the router delivers when one objective is fixed and the other is optimised."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8))
    panel_regret(left, regret)
    panel_cost(right, cost, reference_accuracy)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    regret, cost = trials()
    regret.to_csv(RESULTS_DIR / "trials_regret.csv", index=False)
    cost.to_csv(RESULTS_DIR / "trials_cost.csv", index=False)
    over_alpha = summary(regret, "alpha", regret["risk"], [0.05, 0.10, 0.15, 0.20])
    over_budget = summary(cost, "budget", 1 - cost["routed"], [0.2, 0.4, 0.6, 0.8])
    over_alpha.to_csv(RESULTS_DIR / "summary_regret.csv", index=False)
    over_budget.to_csv(RESULTS_DIR / "summary_cost.csv", index=False)
    delivered(regret, "alpha", [0.05, 0.10, 0.15, 0.20]).to_csv(RESULTS_DIR / "delivered_regret.csv", index=False)
    delivered(cost, "budget", [0.2, 0.4, 0.6, 0.8]).to_csv(RESULTS_DIR / "delivered_cost.csv", index=False)
    print(over_alpha.to_string(index=False))
    print(over_budget.to_string(index=False))
    singles = model_table()
    plot_tradeoff(regret, singles, RESULTS_DIR / "tradeoff.png")
    plot_control(regret, cost, singles.set_index("model").loc[REFERENCE, "accuracy"], RESULTS_DIR / "control.png")

if __name__ == "__main__":
    main()