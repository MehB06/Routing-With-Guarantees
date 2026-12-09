import numpy as np

from online import rolling_rc
from router import regret_losses

def test_rolling_rc():
    rng = np.random.default_rng(0)
    scores = rng.random((2000, 3))
    correct = np.zeros((2000, 3), dtype=bool)
    correct[:, 2] = True
    choices = rolling_rc(scores, correct, [0, 1], 2, alpha=0.1, gamma=0.05)
    losses = regret_losses(choices[:, None], correct, 2)[:, 0]

    assert choices[0] == 2
    assert losses.mean() <= 0.1 + 0.9 / len(losses)
    assert abs(losses.mean() - 0.1) < 0.01