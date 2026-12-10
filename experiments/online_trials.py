from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data.data_loader import load, load_embeddings
from experiments.common import REPORTED_ALPHAS, evaluate, setup
from online import rolling_rc
from router import REFERENCE, regret_losses

RESULTS_DIR = Path(__file__).parent.parent / "results" / "online"
LTT_TRIALS = Path(__file__).parent.parent / "results" / "repeated_trials" / "trials_regret.csv"
SEEDS = range(100)
GAMMA = 0.05

def trials() -> tuple[pd.DataFrame, dict]:
    """Run every seed, we shuffle the held-out queries into a random stream and run Rolling RC on it at every target alpha."""
    data = load()
    embeddings = load_embeddings(data.queries["prompt"].tolist())
    ref = data.models.index(REFERENCE)
    rows, example = [], {}
    for seed in SEEDS:
        held_out, _, scores, order = setup(data, embeddings, seed)
        stream = np.random.default_rng([seed, 2]).permutation(held_out)
        for alpha in REPORTED_ALPHAS:
            choices = rolling_rc(scores[stream], data.correct[stream], order, ref, alpha, GAMMA)
            rows.append({"seed": seed, "alpha": alpha, **evaluate(data, stream, choices)})
            if seed == SEEDS[0]:
                example[alpha] = pd.Series(regret_losses(choices[:, None], data.correct[stream], ref)[:, 0])
        print(f"seed {seed} done")
    return pd.DataFrame(rows), example

def summary(online: pd.DataFrame, ltt: pd.DataFrame) -> pd.DataFrame:
    """Rolling RC and LTT at every target alpha, on the same held-out queries"""
    both = pd.concat([online.assign(method="rolling_rc"), ltt[(ltt["method"] == "ltt") & ltt["alpha"].isin(REPORTED_ALPHAS)]])
    both = both.assign(over_alpha=both["risk"] > both["alpha"], cost=1 - both["saving"])
    return both.groupby(["alpha", "method"]).agg(risk=("risk", "mean"), worst_risk=("risk", "max"), over_alpha=("over_alpha", "sum"), accuracy=("accuracy", "mean"), cost=("cost", "mean")).reset_index()

def plot_stream(example: dict, path: Path) -> None:
    """Rolling RC along one stream with average regret over all queries seen, and the threshold lambda used for every query."""
    fig, axes = plt.subplots(2, len(REPORTED_ALPHAS), figsize=(16, 6.5), sharex=True, sharey="row")
    for (top, bottom), (alpha, regret) in zip(axes.T, example.items()):
        lam = 1 + GAMMA * (regret - alpha).cumsum().shift(fill_value=0)
        top.plot(100 * regret.expanding().mean(), color="#2a78d6", linewidth=1.5, label="Average regret so far")
        top.axhline(100 * alpha, color="#bb2018", linestyle="--", linewidth=1, label="Target α")
        top.set_title(f"α = {alpha:.2f}")
        bottom.plot(lam, color="#2a78d6", linewidth=0.8)
        bottom.set_xlabel("Queries seen")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("Regret (%)")
    axes[1, 0].set_ylabel("Threshold λ")
    axes[0, 0].legend()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    online, example = trials()
    online.to_csv(RESULTS_DIR / "trials_online.csv", index=False)
    table = summary(online, pd.read_csv(LTT_TRIALS))
    table.to_csv(RESULTS_DIR / "summary.csv", index=False)
    print(table.to_string(index=False))
    plot_stream(example, RESULTS_DIR / "stream.png")

if __name__ == "__main__":
    main()