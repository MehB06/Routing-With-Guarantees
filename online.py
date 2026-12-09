import numpy as np

from router import route

def rolling_rc(scores: np.ndarray, correct: np.ndarray, order: list[int], reference: int, alpha: float, gamma: float, lam: float = 1.0) -> np.ndarray:
    """Rolling RC with our router and the regret loss, keeping the scorer fixed (no refit)."""
    choices = []
    for query_scores, query_correct in zip(scores, correct):
        chosen = route(query_scores[None], order, reference, lam)[0]
        regret = float(not query_correct[chosen] and query_correct[reference])
        lam += gamma * (regret - alpha)
        choices.append(chosen)
    return np.array(choices)