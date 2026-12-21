from collections import Counter
import unittest
from unittest.mock import patch

import numpy as np

from feature_selection_benchmark import wrappers


class CachedObjective:
    def __init__(self, scores=None):
        self.scores = scores or {}
        self.cache = {}
        self.cache_hits = 0
        self.checkpoints = ()
        self.requests = Counter()

    def evaluate(self, subset):
        self.requests[subset] += 1
        if subset in self.cache:
            self.cache_hits += 1
        else:
            self.cache[subset] = self.scores.get(subset, 0.5)
        return self.cache[subset]

    def candidates(self, method):
        return []


def search(selector, budget, feature_count=6):
    X = np.zeros((2, feature_count))
    y = np.array([0, 1])
    return selector.search(X, y, X, y, "synthetic", "synthetic", budget=budget)


class PopulationChecked(Exception):
    """Stop the search after inspecting a generation's population."""


class DifferentialEvolutionCacheTest(unittest.TestCase):
    def test_cached_and_shared_offspring_can_replace_targets(self):
        selector = wrappers.DifferentialEvolutionBinarySelector(population_size=4)
        parents = [(0,), (1,), (2,), (3,)]
        trials = iter([(1,), (0, 1), (0, 1), (2,)])
        evaluator = CachedObjective(
            {(0,): 0.6, (1,): 0.9, (2,): 0.75, (3,): 0.75, (0, 1): 0.95}
        )

        def offspring(population, target_index, cached, generator):
            child = next(trials, None)
            if child is None:
                # Slots 1 and 2 can both take the same new mask. Slot 3 ties.
                self.assertEqual(population, [(1,), (0, 1), (0, 1), (3,)])
                raise PopulationChecked
            self.assertEqual(population, parents)
            return child

        with (
            patch.object(wrappers, "BudgetedHoldout", return_value=evaluator),
            patch.object(selector, "_initial_population", return_value=parents),
            patch.object(selector, "_offspring", side_effect=offspring),
            self.assertRaises(PopulationChecked),
        ):
            search(selector, budget=6)

        self.assertEqual(len(evaluator.cache), 5)
        self.assertEqual(evaluator.requests[(0, 1)], 2)
        self.assertEqual(evaluator.cache_hits, 3)

    def test_budget_limit_still_allows_cached_trials_in_final_generation(self):
        selector = wrappers.DifferentialEvolutionBinarySelector(population_size=4)
        evaluator = CachedObjective()
        with (
            patch.object(wrappers, "BudgetedHoldout", return_value=evaluator),
            patch.object(
                selector, "_initial_population", return_value=[(0,), (1,), (2,), (3,)]
            ),
            patch.object(
                selector, "_offspring", side_effect=[(0, 1), (0, 1), (0, 2), (0,)]
            ),
        ):
            result = search(selector, budget=5)

        self.assertEqual(result.unique_evaluations, 5)
        self.assertEqual(evaluator.requests[(0, 1)], 2)
        self.assertEqual(evaluator.requests[(0,)], 2)
        self.assertNotIn((0, 2), evaluator.requests)

    def test_search_terminates_when_smaller_space_is_exhausted(self):
        selector = wrappers.DifferentialEvolutionBinarySelector(population_size=4)
        evaluator = CachedObjective()
        with patch.object(wrappers, "BudgetedHoldout", return_value=evaluator):
            result = search(selector, budget=10, feature_count=2)
        self.assertEqual(result.unique_evaluations, 3)
        self.assertEqual(result.stop_reason, "search_space_exhausted")


class LocalSearchBudgetTest(unittest.TestCase):
    def test_partial_final_neighborhood_fills_the_budget(self):
        X = np.zeros((8, 6))
        y = np.tile([0, 1], 4)
        visited = []
        evaluate = wrappers.BudgetedHoldout.evaluate

        def record(evaluator, subset):
            visited.append(subset)
            return evaluate(evaluator, subset)

        def run():
            return wrappers.LocalSearchSelector().search(
                X, y, X, y, "gaussian_nb", "synthetic",
                budget=3, checkpoint_evaluations=(1, 3),
            )

        with patch.object(wrappers.BudgetedHoldout, "evaluate", record):
            result = run()
            first = visited.copy()
            visited.clear()
            repeated = run()

        self.assertEqual(first, visited)
        self.assertEqual(result, repeated)
        self.assertEqual(len(set(first)), 3)
        self.assertTrue(all(len(set(first[0]) ^ set(mask)) == 1 for mask in first[1:]))
        self.assertEqual(result.unique_evaluations, 3)
        self.assertEqual(result.diagnostics["partial_neighborhood_evaluations"], 2)
        self.assertEqual(
            [step.metadata["checkpoint_evaluations"] for step in result.checkpoints],
            [1, 3],
        )
        self.assertEqual(result.checkpoints[-1].indices, min(first))

    def test_terminates_when_every_nonempty_mask_is_cached(self):
        X = np.zeros((8, 1))
        y = np.tile([0, 1], 4)
        result = wrappers.LocalSearchSelector().search(
            X, y, X, y, "gaussian_nb", "synthetic", budget=10
        )
        self.assertEqual(result.unique_evaluations, 1)
        self.assertEqual(result.stop_reason, "search_space_exhausted")


class TideStagnationTest(unittest.TestCase):
    def test_restart_progress_skips_stagnation_safeguard(self):
        selector = wrappers.TideGammaZeroSelector(
            population_size=4, use_filter_init=False, entropy_threshold=1.0
        )
        evaluator = CachedObjective()
        singleton_masks = np.eye(6, dtype=bool)
        populations = [singleton_masks[:4].copy(), singleton_masks[1:5].copy()]

        def offspring(population, scores, target, entropy, generator):
            if (4,) in evaluator.cache:
                return singleton_masks[5]
            return population[target]

        with (
            patch.object(wrappers, "BudgetedHoldout", return_value=evaluator),
            patch.object(selector, "_random_population", side_effect=populations),
            patch.object(selector, "_trial", side_effect=offspring),
        ):
            result = search(selector, budget=6)

        self.assertEqual(result.unique_evaluations, 6)
        self.assertEqual(result.diagnostics["restart_count"], 1)
        self.assertEqual(result.diagnostics["stagnation_evaluations"], 0)

    def test_safeguard_skips_cached_draw_and_evaluates_unseen_mask(self):
        selector = wrappers.TideGammaZeroSelector(
            population_size=4, use_filter_init=False, entropy_restart=False
        )
        evaluator = CachedObjective()
        singleton_masks = np.eye(6, dtype=bool)
        populations = [singleton_masks[:4].copy(), singleton_masks[:1], singleton_masks[4:5]]

        def offspring(population, scores, target, entropy, generator):
            return population[target]

        with (
            patch.object(wrappers, "BudgetedHoldout", return_value=evaluator),
            patch.object(selector, "_random_population", side_effect=populations),
            patch.object(selector, "_trial", side_effect=offspring),
        ):
            result = search(selector, budget=5)

        self.assertEqual(result.unique_evaluations, 5)
        self.assertEqual(result.diagnostics["generation_count"], 1)
        self.assertEqual(result.diagnostics["stagnation_evaluations"], 1)
        self.assertEqual(evaluator.requests[(0,)], 2)
        self.assertIn((4,), evaluator.cache)

    def test_repeated_draws_fall_back_to_an_available_mask(self):
        cache = {(0,): 0.8, (1,): 0.7}
        self.assertEqual(wrappers._unseen_subset(cache, 2, lambda: (0,)), (0, 1))
