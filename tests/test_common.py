import numpy as np
import pandas as pd

from data.data_loader import RoutingData
from experiments.common import choice_matrix, reference_losses, uncalibrated, uncalibrated_dual
from ltt import calibrate
from router import GRID, REFERENCE

def test_uncalibrated():
    losses = np.zeros((1000, 4), dtype=int)
    losses[:50, 1] = 1
    losses[:98, 2] = 1
    losses[:200, 3] = 1
    assert uncalibrated(losses, 0.1) == 2
    assert calibrate(losses, 0.1, 0.1) == 1

    losses[:, 0] = 1
    assert uncalibrated(losses, 0.1) is None

def test_choice_matrix():
    scores = np.array([[0.9, 0.8, 0.5],
                       [0.2, 0.7, 0.5],
                       [0.9, 0.3, 0.5]])
    data = RoutingData(pd.DataFrame({"dataset_id": ["a"] * 3}), ["cheap", "mid", REFERENCE], np.ones((3, 3), dtype=bool), np.ones((3, 3)))
    choices = choice_matrix(data, scores, [0, 1], np.arange(3))
    assert choices.shape == (3, 101)
    assert choices[:, 0].tolist() == [0, 0, 0]
    assert choices[:, -1].tolist() == [2, 2, 2]
    assert choices[:, 85].tolist() == [0, 2, 0]

def test_uncalibrated_dual():
    losses = np.zeros((1000, 4), dtype=bool)
    losses[:50, 1] = True
    losses[:80, 2] = True
    losses[:300, 3] = True
    gain = np.zeros((1000, 4), dtype=bool)
    gain[:500, 0] = True
    gain[:700, 1] = True
    gain[:600, 2] = True
    gain[:900, 3] = True
    assert uncalibrated_dual(losses, gain, 0.1) == 1

    losses[:] = True
    assert uncalibrated_dual(losses, gain, 0.1) is None

def test_reference_losses():
    scores = np.array([[0.9, 0.8, 0.5],
                       [0.2, 0.7, 0.5],
                       [0.9, 0.3, 0.5]])
    correct = np.array([[False, True, True],
                        [True, False, True],
                        [False, False, False]])
    cost = np.ones((3, 3))
    cost[2, 0] = np.nan
    data = RoutingData(pd.DataFrame({"dataset_id": ["a"] * 3}), ["cheap", "mid", REFERENCE], correct, cost)
    losses = reference_losses(data, scores, [0, 1], np.arange(3))
    assert losses.shape == (3, 101)
    assert not losses[:, 0].any()
    assert GRID[40] == 0.6
    assert losses[:, 40].tolist() == [True, True, False]
    assert losses[:, -1].tolist() == [True, False, False]