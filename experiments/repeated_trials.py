from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from data.data_loader import load, load_embeddings
from experiments.common import REPORTED_ALPHAS, REPORTED_BUDGETS, control_cost, control_regret, setup, single_model_rows
from router import REFERENCE

RESULTS_DIR = Path(__file__).parent.parent / "results" / "repeated_trials"
SEEDS = range(100)
LABELLED = [REFERENCE, "gpt-5", "qwen3-235b-a22b-2507", "deepseek-v3-0324"]

def trials() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run every seed on both sides: one row per seed, target and method, for regret control and for cost control, and one row per seed and model used alone."""
    data = load()
    embeddings = load_embeddings(data.queries["prompt"].tolist())
    regret, cost, single = [], [], []
    for seed in SEEDS:
        held_out, sample, scores, order = setup(data, embeddings, seed)
        regret.extend(control_regret(data, seed, held_out, sample, scores, order))
        cost.extend(control_cost(data, seed, held_out, sample, scores, order))
        single.extend(single_model_rows(data, seed, held_out))
        print(f"seed {seed} done")
    return pd.DataFrame(regret), pd.DataFrame(cost), pd.DataFrame(single)

def summary(table: pd.DataFrame, target: str, measured: pd.Series, levels: list[float]) -> pd.DataFrame:
    """Number of splits where the measured value is over its target, per method, at the given target levels."""
    table = table.assign(over_target=measured > table[target])
    table = table[table[target].isin(levels)]
    return table.pivot_table(index=target, columns="method", values="over_target", aggfunc="sum").astype(int).reset_index()

def delivered(table: pd.DataFrame, target: str, levels: list[float]) -> pd.DataFrame:
    """Mean accuracy, share of queries sent to the reference and dollar cost (share of always using the reference) of the LTT router over the splits, at the given target levels."""
    means = table[(table["method"] == "ltt") & table[target].isin(levels)].groupby(target)[["accuracy", "routed", "saving"]].mean()
    return pd.DataFrame({"accuracy": means["accuracy"], "to_reference": 1 - means["routed"], "dollar_cost": 1 - means["saving"]}).reset_index()

def plot_tradeoff(regret: pd.DataFrame, single: pd.DataFrame, path: Path) -> None:
    """Accuracy against cost: the LTT router (one point per alpha) and every single model, mean and one standard deviation over the splits."""
    router = regret[regret["method"] == "ltt"].groupby("alpha")[["saving", "accuracy"]].agg(["mean", "std"])
    models = single.groupby("model")[["saving", "accuracy"]].agg(["mean", "std"])
    plt.figure(figsize=(7.5, 5.2))
    plt.errorbar(100 * (1 - router["saving"]["mean"]), 100 * router["accuracy"]["mean"], xerr=100 * router["saving"]["std"], yerr=100 * router["accuracy"]["std"], fmt="o-", color="#2a78d6", linewidth=2, markersize=4, elinewidth=1, capsize=2, label="Router with LTT (one point per target α)")
    for alpha in REPORTED_ALPHAS:
        plt.annotate(f"α = {alpha:.2f}", (100 * (1 - router["saving"]["mean"][alpha]), 100 * router["accuracy"]["mean"][alpha]), textcoords="offset points", xytext=(8, -12), fontsize=8, color="#2a78d6")
    plt.errorbar(100 * (1 - models["saving"]["mean"]), 100 * models["accuracy"]["mean"], xerr=100 * models["saving"]["std"], yerr=100 * models["accuracy"]["std"], fmt="o", color="#52514e", markersize=4.5, elinewidth=1, capsize=2, zorder=3, label="Single models")
    for model in LABELLED:
        plt.annotate(model, (100 * (1 - models["saving"]["mean"][model]), 100 * models["accuracy"]["mean"][model]), textcoords="offset points", xytext=(6, -10), fontsize=7.5, color="#52514e")
    plt.xlabel(f"Cost (% of always using {REFERENCE})")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy against cost (mean ± 1 std over 100 splits)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()

def panel_regret(ax, regret: pd.DataFrame) -> None:
    """Control regret: cost of the LTT router against the regret target alpha, mean and one standard deviation over the splits."""
    saving = regret[regret["method"] == "ltt"].groupby("alpha")["saving"].agg(["mean", "std"])
    ax.plot(saving.index, 100 * (1 - saving["mean"]), "o-", color="#2a78d6", linewidth=2, markersize=4, label="Router with LTT")
    ax.fill_between(saving.index, 100 * (1 - saving["mean"] - saving["std"]), 100 * (1 - saving["mean"] + saving["std"]), color="#2a78d6", alpha=0.2, linewidth=0, label="± 1 std over splits")
    ax.plot([0, saving.index[0]], [100, 100 * (1 - saving["mean"].iloc[0])], "--", color="#2a78d6", linewidth=1.5)
    ax.plot(0, 100, "o", color="#52514e", markersize=5, label=f"Always {REFERENCE}")
    ax.set_xlabel("Regret target α (fixed)")
    ax.set_ylabel(f"Cost (% of always using {REFERENCE})")
    ax.set_title("Control regret, minimise cost")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(alpha=0.3)

def panel_cost(ax, cost: pd.DataFrame, reference_accuracy: float) -> None:
    """Control cost: accuracy of the LTT router against the budget on the share of queries sent to the reference, mean and one standard deviation over the splits."""
    accuracy = cost[cost["method"] == "ltt"].groupby("budget")["accuracy"].agg(["mean", "std"])
    ax.plot(100 * accuracy.index, 100 * accuracy["mean"], "s-", color="#bb2018", linewidth=2, markersize=4, label="Router with LTT")
    ax.fill_between(100 * accuracy.index, 100 * (accuracy["mean"] - accuracy["std"]), 100 * (accuracy["mean"] + accuracy["std"]), color="#bb2018", alpha=0.2, linewidth=0, label="± 1 std over splits")
    ax.plot([100 * accuracy.index[-1], 100], [100 * accuracy["mean"].iloc[-1], 100 * reference_accuracy], "--", color="#bb2018", linewidth=1.5)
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
    regret, cost, single = trials()
    regret.to_csv(RESULTS_DIR / "trials_regret.csv", index=False)
    cost.to_csv(RESULTS_DIR / "trials_cost.csv", index=False)
    single.to_csv(RESULTS_DIR / "trials_single.csv", index=False)
    over_alpha = summary(regret, "alpha", regret["risk"], REPORTED_ALPHAS)
    over_budget = summary(cost, "budget", 1 - cost["routed"], REPORTED_BUDGETS)
    over_alpha.to_csv(RESULTS_DIR / "summary_regret.csv", index=False)
    over_budget.to_csv(RESULTS_DIR / "summary_cost.csv", index=False)
    delivered(regret, "alpha", REPORTED_ALPHAS).to_csv(RESULTS_DIR / "delivered_regret.csv", index=False)
    delivered(cost, "budget", REPORTED_BUDGETS).to_csv(RESULTS_DIR / "delivered_cost.csv", index=False)
    print(over_alpha.to_string(index=False))
    print(over_budget.to_string(index=False))
    plot_tradeoff(regret, single, RESULTS_DIR / "tradeoff.png")
    plot_control(regret, cost, single.loc[single["model"] == REFERENCE, "accuracy"].mean(), RESULTS_DIR / "control.png")

if __name__ == "__main__":
    main()