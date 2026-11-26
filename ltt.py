import numpy as np
from scipy.stats import binom

def binomial_pvalue(failures: np.ndarray, n: int, alpha: float) -> np.ndarray:
    """Probability of at most 'failures' failures in n queries if the true risk is alpha, one value per failure count."""
    return binom.cdf(failures, n, alpha)

def fixed_sequence_test(pvalues: np.ndarray, delta: float) -> int:
    """Number of leading p-values at most delta, stopping at the first p-value greater than delta."""
    count = 0 
    for p in pvalues:
        if not p <= delta:
            break
        count += 1
    return count

def calibrate(losses: np.ndarray, alpha: float, delta: float) -> int | None:
    """Index of the last certified lambda (we order the columns from safest to riskiest), or None if no lambda is certified."""
    n = losses.shape[0]
    failures = losses.sum(axis=0)
    pvalues = binomial_pvalue(failures, n, alpha)
    k = fixed_sequence_test(pvalues, delta)
    return k-1 if k > 0 else None

def pareto_order(risk: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Indices of the configurations no other one beats on both risk and gain, lowest risk first"""
    keep, best = [], -np.inf
    for i in np.lexsort((-gain, risk)):
        if gain[i] > best:
            keep.append(i)
            best = gain[i]
    return np.array(keep)

def pareto_calibrate(losses: np.ndarray, gain: np.ndarray, alpha: float, delta: float, rng: np.random.Generator) -> int | None:
    """Pareto testing: build the front on one half of the rows, calibrate along it on the other half. Column index of the chosen configuration, or None if none is certified"""
    rows = rng.permutation(len(losses))
    first, second = rows[: len(rows) // 2], rows[len(rows) // 2 :]
    front = pareto_order(losses[first].mean(axis=0), gain[first].mean(axis=0))
    k = calibrate(losses[second][:, front], alpha, delta)
    return None if k is None else int(front[k])