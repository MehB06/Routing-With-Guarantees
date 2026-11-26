import numpy as np
from ltt import binomial_pvalue, fixed_sequence_test, calibrate, pareto_order, pareto_calibrate

def test_binomial_pvalue():
    assert abs(binomial_pvalue(220, 1000, 0.25) - 0.0147) < 1e-3
    assert abs(binomial_pvalue(240, 1000, 0.25) - 0.2449) < 1e-3

def test_fixed_sequence_test():
    assert fixed_sequence_test(np.array([0.01, 0.02, 0.50, 0.01]), 0.1) == 2
    assert fixed_sequence_test(np.array([0.50, 0.01]), 0.1) == 0
    assert fixed_sequence_test(np.array([0.01, 0.02]), 0.1) == 2
    assert fixed_sequence_test(np.array([0.01, np.nan, 0.01]), 0.1) == 1

def test_calibrate():
    losses = np.zeros((1000, 4), dtype=int)
    assert calibrate(losses, 0.1, 0.1) == 3

    losses[:50, 1] = 1
    losses[:200, 2] = 1
    losses[:50, 3] = 1
    assert calibrate(losses, 0.1, 0.1) == 1

    losses[:, 0] = 1
    assert calibrate(losses, 0.1, 0.1) is None

def test_pareto_order():
    risk = np.array([0.1, 0.2, 0.3, 0.4])
    gain = np.array([0.5, 0.4, 0.6, 0.6])
    assert pareto_order(risk, gain).tolist() == [0, 2]

    shuffle = np.array([3, 1, 0, 2])
    assert sorted(shuffle[pareto_order(risk[shuffle], gain[shuffle])]) == [0, 2]

def test_pareto_calibrate():
    losses = np.zeros((1000, 4), dtype=bool)
    losses[:50, 1] = True
    losses[:500, 2] = True
    losses[:100, 3] = True
    gain = np.zeros((1000, 4), dtype=bool)
    gain[:500, 0] = True
    gain[:700, 1] = True
    gain[:900, 2] = True
    gain[:300, 3] = True
    assert pareto_calibrate(losses, gain, 0.1, 0.1, np.random.default_rng(0)) == 1

    losses[:] = True
    assert pareto_calibrate(losses, gain, 0.1, 0.1, np.random.default_rng(0)) is None