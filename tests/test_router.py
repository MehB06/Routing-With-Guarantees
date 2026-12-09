import numpy as np

from router import GRID, budget_losses, candidate_order, choice_matrix, fit_scorer, regret_losses, route, split

SCORES = np.array([[0.9, 0.8, 0.5],
                   [0.2, 0.7, 0.5],
                   [0.9, 0.3, 0.5]])

def test_split():
    datasets = np.repeat(["a", "b", "c"], [10, 25, 100])
    train, cal, test = split(datasets, seed=0)
    assert (len(train), len(cal), len(test)) == (81, 27, 27)

    together = np.sort(np.concatenate([train, cal, test]))
    assert np.array_equal(together, np.arange(len(datasets)))

    for part in (train, cal, test):
        assert set(datasets[part]) == set(datasets)

    again, _, _ = split(datasets, seed=0)
    other, _, _ = split(datasets, seed=1)
    assert np.array_equal(train, again)
    assert not np.array_equal(train, other)

def test_candidate_order():
    cost = np.array([[3.0, 1.0, 5.0, 2.0],
                     [3.0, 1.0, 5.0, 2.0],
                     [0.0, 9.0, 5.0, 2.0]])
    correct = np.array([[1, 0, 1, 1],
                        [1, 0, 1, 0],
                        [0, 1, 0, 1]], dtype=bool)
    assert candidate_order(cost, correct, np.array([0, 1]), reference=2) == [1, 3, 0]
    assert candidate_order(cost, correct, np.array([0, 1]), reference=3) == [1]

    dominated = correct.copy()
    dominated[0, 3] = False
    assert candidate_order(cost, dominated, np.array([0, 1]), reference=2) == [1, 0]

def test_route():
    assert route(SCORES, [0, 1], 2, 1.0).tolist() == [2, 2, 2]
    assert route(SCORES, [0, 1], 2, 0.0).tolist() == [0, 0, 0]
    assert route(SCORES, [0, 1], 2, 0.6).tolist() == [0, 1, 0]

def test_fit_scorer():
    embeddings = np.array([[0.0], [0.1], [1.0], [1.1], [0.05]])
    correct = np.array([[True, True],
                        [True, False],
                        [False, True],
                        [False, True],
                        [False, False]])
    scores = fit_scorer(embeddings, correct, np.array([0, 1, 2, 3]), k=2)
    assert scores[4].tolist() == [1.0, 0.5]
    assert scores[2].tolist() == [0.0, 1.0]

def test_choice_matrix_and_losses():
    choices = choice_matrix(SCORES, [0, 1], 2)
    assert choices.shape == (3, 101)
    assert GRID[15] == 0.85 and GRID[40] == 0.6
    assert choices[:, 0].tolist() == [2, 2, 2]
    assert choices[:, 15].tolist() == [0, 2, 0]
    assert choices[:, 40].tolist() == [0, 1, 0]
    assert choices[:, -1].tolist() == [0, 0, 0]

    correct = np.array([[False, True, True],
                        [True, False, True],
                        [False, False, False]])
    regret = regret_losses(choices, correct, 2)
    assert not regret[:, 0].any()
    assert regret[:, 40].tolist() == [True, True, False]
    assert regret[:, -1].tolist() == [True, False, False]

    budget = budget_losses(choices, 2)
    assert budget[:, 0].all()
    assert budget[:, 15].tolist() == [False, True, False]
    assert not budget[:, -1].any()