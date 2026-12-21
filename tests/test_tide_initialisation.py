import unittest
from unittest.mock import patch

import numpy as np

from feature_selection_benchmark import wrappers


class SyntheticEvaluator:
    def __init__(self):
        self.cache = {}

    def evaluate(self, subset):
        score = 0.5 + sum(index + 1 for index in subset) / 100
        self.cache[subset] = score
        return score


class PopulationChecked(Exception):
    """Stop the search after inspecting the refreshed population."""


class TideInitialisationTest(unittest.TestCase):
    def test_population_matches_scores_after_initialisation_and_restart(self):
        selector = wrappers.TideGammaZeroSelector(
            population_size=4, use_filter_init=False, entropy_threshold=1.0
        )
        evaluator = SyntheticEvaluator()
        population_draws = []

        def draw_empty_masks(generator, count, feature_count):
            population_draws.append(count)
            return np.zeros((count, feature_count), dtype=bool)

        def inspect_population(population, scores, current, entropy, generator):
            for mask, score in zip(population, scores, strict=True):
                subset = tuple(np.flatnonzero(mask))
                self.assertTrue(subset)
                self.assertEqual(score, evaluator.cache[subset])
            if population_draws.count(selector.population_size) == 2:
                raise PopulationChecked
            return population[current].copy()

        with (
            patch.object(wrappers, "BudgetedHoldout", return_value=evaluator),
            patch.object(selector, "_random_population", side_effect=draw_empty_masks),
            patch.object(selector, "_trial", side_effect=inspect_population),
            self.assertRaises(PopulationChecked),
        ):
            X = np.zeros((2, 20))
            y = np.array([0, 1])
            selector.search(X, y, X, y, "synthetic", "synthetic", budget=100)

        self.assertEqual(population_draws[:2], [4, 4])
