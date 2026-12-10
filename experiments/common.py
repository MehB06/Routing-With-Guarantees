import numpy as np

from data.data_loader import RoutingData
from router import GRID, REFERENCE, budget_losses, candidate_order, choice_matrix, fit_scorer, regret_losses, route, split
from ltt import calibrate

ALPHAS = np.round(np.linspace(0.01, 0.30, 30), 2)
BUDGETS = np.round(np.linspace(0.1, 0.9, 9), 1)
DELTA = 0.10
REPORTED_ALPHAS = [0.05, 0.10, 0.15, 0.20]
REPORTED_BUDGETS = [0.2, 0.4, 0.6, 0.8]

def evaluate(data: RoutingData, rows: np.ndarray, choice: np.ndarray) -> dict:
    """Risk, accuracy, mean cost, saving and routed fraction on the given rows"""
    ref = data.models.index(REFERENCE)
    right = data.correct[rows, choice]
    loss = ~right & data.correct[rows, ref]
    routed = choice != ref
    mean_cost = data.cost[rows, choice].mean()
    return {
        "risk": loss.mean(),
        "accuracy": right.mean(),
        "mean_cost": mean_cost,
        "saving": 1 - mean_cost / data.cost[rows, ref].mean(),
        "routed": routed.mean(),
    }

def single_model_rows(data: RoutingData, seed: int, held_out: np.ndarray) -> list[dict]:
    """Single model, measured on the held-out queries of the split"""
    return [{"seed": seed, "model": model, **evaluate(data, held_out, np.full(len(held_out), j))} for j, model in enumerate(data.models)]

def uncalibrated(losses: np.ndarray, target: float) -> int | None:
    """Index of the last lambda before the calibration loss rate exceeds the target (the LTT walk without the test), or None if the first one already does"""
    passed = losses.mean(axis=0) <= target
    k = len(passed) if passed.all() else int(np.argmin(passed))
    return k - 1 if k > 0 else None

def setup(data: RoutingData, embeddings: np.ndarray, seed: int) -> tuple:
    """Fit on train, pool the rest as the held-out queries, and draw the calibration sample from them with replacement, using its own random stream"""
    train, cal, test = split(data.queries["dataset_id"].to_numpy(), seed)
    scores = fit_scorer(embeddings, data.correct, train)
    order = candidate_order(data.cost, train, data.models.index(REFERENCE))
    held_out = np.concatenate([cal, test])
    sample = np.random.default_rng([seed, 1]).choice(held_out, size=len(cal), replace=True)
    return held_out, sample, scores, order

def control_regret(data: RoutingData, seed: int, held_out: np.ndarray, sample: np.ndarray, scores: np.ndarray, order: list[int]) -> list[dict]:
    """Control regret: for every target alpha, choose lambda on the sample with each method (walking from lambda = 1.00 down), then measure on all held-out queries"""
    ref = data.models.index(REFERENCE)
    losses = regret_losses(choice_matrix(scores[sample], order, ref), data.correct[sample], ref)
    rows = []
    for alpha in ALPHAS:
        indices = {"ltt": calibrate(losses, alpha, DELTA), "uncalibrated": uncalibrated(losses, alpha)}
        for method, k in indices.items():
            lam = GRID[0] if k is None else GRID[k]
            choice = route(scores[held_out], order, ref, lam)
            rows.append({"seed": seed, "alpha": alpha, "method": method, "lambda_hat": lam, **evaluate(data, held_out, choice)})
    return rows

def control_cost(data: RoutingData, seed: int, held_out: np.ndarray, sample: np.ndarray, scores: np.ndarray, order: list[int]) -> list[dict]:
    """Control cost: for every budget on the share of queries sent to the reference, choose lambda on the sample with each method (walking from lambda = 0.00 up), then measure on all held-out queries. If nothing is certified, every query goes to the cheapest candidate."""
    ref = data.models.index(REFERENCE)
    losses = budget_losses(choice_matrix(scores[sample], order, ref), ref)[:, ::-1]
    grid = GRID[::-1]
    rows = []
    for budget in BUDGETS:
        indices = {"ltt": calibrate(losses, budget, DELTA), "uncalibrated": uncalibrated(losses, budget)}
        for method, k in indices.items():
            lam = np.nan if k is None else grid[k]
            choice = np.full(len(held_out), order[0]) if k is None else route(scores[held_out], order, ref, lam)
            rows.append({"seed": seed, "budget": budget, "method": method, "lambda_hat": lam, **evaluate(data, held_out, choice)})
    return rows