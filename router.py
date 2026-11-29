import numpy as np
from sklearn.neighbors import NearestNeighbors

REFERENCE = "gemini-2.5-pro"
GRID = np.round(np.linspace(1, 0, 101), 2)

def split(datasets: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row indices for train, calibration and test (60/20/20), shuffled within each dataset"""
    rng = np.random.default_rng(seed)
    train, cal, test = [], [], []
    for name in np.unique(datasets):
        rows = np.flatnonzero(datasets == name)
        rng.shuffle(rows)
        a, b = int(0.6 * len(rows)), int(0.8 * len(rows))
        train.append(rows[:a])
        cal.append(rows[a:b])
        test.append(rows[b:])
    return np.concatenate(train), np.concatenate(cal), np.concatenate(test)

def candidate_order(cost: np.ndarray, train: np.ndarray, reference: int) -> list[int]:
    """Model indices strictly cheaper than the reference by mean cost on the training rows, cheapest first"""
    mean_cost = cost[train].mean(axis=0)
    return [int(j) for j in np.argsort(mean_cost) if mean_cost[j] < mean_cost[reference]]

def route(scores: np.ndarray, order: list[int], reference: int, lam: float) -> np.ndarray:
    """Chosen model per query: the first candidate in order with score > lam, else the reference model"""
    choice = np.full(len(scores), reference)
    undecided = np.ones(len(scores), dtype=bool)
    for j in order:
        accept = undecided & (scores[:, j] > lam)
        choice[accept] = j
        undecided &= ~accept
    return choice

def fit_scorer(embeddings: np.ndarray, correct: np.ndarray, train: np.ndarray, k: int = 40) -> np.ndarray:
    """Score per query and model: the share of its k nearest training queries that the model got right"""
    knn = NearestNeighbors(n_neighbors=k).fit(embeddings[train])
    _, idx = knn.kneighbors(embeddings)
    neighbours = train[idx]
    return correct[neighbours].mean(axis=1)