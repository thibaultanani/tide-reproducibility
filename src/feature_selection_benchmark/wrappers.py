"""The wrapper searches used in the paper and their shared cached evaluator."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib

import numpy as np
from sklearn.metrics import balanced_accuracy_score, log_loss

from .contracts import Candidate
from .learners import build_learner, stable_seed
from .selectors.anova import AnovaSelector


def balanced_log_loss(y_true, probabilities):
    """Negative class-balanced log loss, with equal weight per class."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    losses = []
    for label in (0, 1):
        mask = y_true == label
        if not np.any(mask):
            continue
        losses.append(log_loss(y_true[mask], probabilities[mask], labels=[0, 1]))
    return float(-np.mean(losses))


@dataclass(frozen=True)
class SearchResult:
    candidates: list[Candidate]
    unique_evaluations: int
    cache_hits: int
    stop_reason: str
    checkpoints: tuple[Candidate, ...] = ()
    diagnostics: dict = field(default_factory=dict)
    trajectory: tuple[Candidate, ...] = ()


class BudgetedHoldout:
    def __init__(
        self,
        train_X,
        train_y,
        evaluation_X,
        evaluation_y,
        learner_name,
        dataset_id,
        budget=10_000,
        stability_penalty=0.0,
        metric="balanced_accuracy",
        checkpoint_evaluations=(),
    ):
        self.train_X, self.train_y = train_X, train_y
        self.evaluation_X, self.evaluation_y = evaluation_X, evaluation_y
        self.learner_name, self.dataset_id, self.budget = (
            learner_name,
            dataset_id,
            budget,
        )
        self.stability_penalty = float(stability_penalty)
        self.metric = metric
        if self.stability_penalty and (
            metric != "balanced_accuracy"
            or not isinstance(evaluation_X, (list, tuple))
            or len(evaluation_X) < 2
        ):
            raise ValueError("the paired BA penalty requires at least two CV folds")
        self.cache, self.archive = {}, {}
        self.cache_hits = 0
        self.checkpoint_evaluations = tuple(checkpoint_evaluations)
        if tuple(
            sorted(set(self.checkpoint_evaluations))
        ) != self.checkpoint_evaluations or any(
            value < 1 or value > budget for value in self.checkpoint_evaluations
        ):
            raise ValueError(
                "checkpoint evaluations must be unique, increasing, and within the budget"
            )
        self.checkpoints = []
        self._next_checkpoint = 0
        # A differential objective compares every subset with the same
        # all-feature prediction on every supplied fold.  Cache those scores:
        # they depend only on the folds and learner, never on the subset.
        self._all_fold_scores = None

    def _baseline_fold_scores(self):
        if self._all_fold_scores is None:
            if not isinstance(self.evaluation_X, (list, tuple)):
                raise RuntimeError(
                    "a stability penalty requires cross-validation folds"
                )
            scores = []
            for (fold_train_X, fold_eval_X), (fold_train_y, fold_eval_y) in zip(
                self.evaluation_X, self.evaluation_y
            ):
                indices = tuple(range(fold_train_X.shape[1]))
                baseline = build_learner(self.learner_name, dataset_id=self.dataset_id)
                baseline.fit(fold_train_X[:, indices], fold_train_y)
                scores.append(
                    float(
                        balanced_accuracy_score(
                            fold_eval_y, baseline.predict(fold_eval_X[:, indices])
                        )
                    )
                )
            self._all_fold_scores = np.asarray(scores, dtype=float)
        return self._all_fold_scores

    def can_evaluate(self, subsets):
        return (
            len(
                {
                    tuple(sorted(s))
                    for s in subsets
                    if tuple(sorted(s)) not in self.cache
                }
            )
            + len(self.cache)
            <= self.budget
        )

    def evaluate(self, subset):
        key = tuple(sorted(subset))
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        if len(self.cache) >= self.budget:
            raise RuntimeError("budget exhausted")
        if isinstance(self.evaluation_X, (list, tuple)):
            scores = []
            for (fold_train_X, fold_eval_X), (fold_train_y, fold_eval_y) in zip(
                self.evaluation_X, self.evaluation_y
            ):
                model = build_learner(self.learner_name, dataset_id=self.dataset_id)
                model.fit(fold_train_X[:, key], fold_train_y)
                if self.metric == "balanced_accuracy":
                    scores.append(
                        float(
                            balanced_accuracy_score(
                                fold_eval_y, model.predict(fold_eval_X[:, key])
                            )
                        )
                    )
                elif self.metric == "neg_log_loss":
                    scores.append(
                        float(
                            -log_loss(
                                fold_eval_y,
                                model.predict_proba(fold_eval_X[:, key])[:, 1],
                                labels=[0, 1],
                            )
                        )
                    )
                elif self.metric == "neg_balanced_log_loss":
                    scores.append(
                        balanced_log_loss(
                            fold_eval_y, model.predict_proba(fold_eval_X[:, key])[:, 1]
                        )
                    )
                else:
                    raise ValueError(f"Unknown wrapper metric: {self.metric}")
            score = float(np.mean(scores))
            if self.stability_penalty:
                deltas = np.asarray(scores) - self._baseline_fold_scores()
                paired_se = float(np.std(deltas, ddof=1) / np.sqrt(len(deltas)))
                score -= self.stability_penalty * paired_se
        else:
            model = build_learner(self.learner_name, dataset_id=self.dataset_id)
            model.fit(self.train_X[:, key], self.train_y)
            if self.metric == "balanced_accuracy":
                score = float(
                    balanced_accuracy_score(
                        self.evaluation_y, model.predict(self.evaluation_X[:, key])
                    )
                )
            elif self.metric == "neg_log_loss":
                score = float(
                    -log_loss(
                        self.evaluation_y,
                        model.predict_proba(self.evaluation_X[:, key])[:, 1],
                        labels=[0, 1],
                    )
                )
            elif self.metric == "neg_balanced_log_loss":
                score = balanced_log_loss(
                    self.evaluation_y,
                    model.predict_proba(self.evaluation_X[:, key])[:, 1],
                )
            else:
                raise ValueError(f"Unknown wrapper metric: {self.metric}")
        self.cache[key] = score
        previous = self.archive.get(len(key))
        if previous is None or score > previous[1]:
            self.archive[len(key)] = (key, score)
        while (
            self._next_checkpoint < len(self.checkpoint_evaluations)
            and len(self.cache) >= self.checkpoint_evaluations[self._next_checkpoint]
        ):
            checkpoint = self.checkpoint_evaluations[self._next_checkpoint]
            best = min(self.cache, key=lambda item: (-self.cache[item], item))
            self.checkpoints.append(
                Candidate(
                    best,
                    {
                        "optimization_ba": self.cache[best],
                        "optimization_score": self.cache[best],
                        "checkpoint_evaluations": checkpoint,
                    },
                )
            )
            self._next_checkpoint += 1
        return score

    def candidates(self, method):
        return [
            Candidate(
                k,
                {
                    "selector": method,
                    "optimization_ba": v,
                    "optimization_score": v,
                    "stability_penalty": self.stability_penalty,
                },
            )
            for _, (k, v) in sorted(self.archive.items())
        ]

    def trajectory_step(self, subset):
        key = tuple(sorted(subset))
        return Candidate(
            key,
            {
                "optimization_score": self.cache[key],
                "checkpoint_evaluations": len(self.cache),
            },
        )


class SFSSelector:
    name = "sfs"

    def search(
        self,
        train_X,
        train_y,
        evaluation_X,
        evaluation_y,
        learner_name,
        dataset_id,
        budget=10_000,
        stability_penalty=0.0,
        metric="balanced_accuracy",
        checkpoint_evaluations=(),
    ):
        evaluator = BudgetedHoldout(
            train_X,
            train_y,
            evaluation_X,
            evaluation_y,
            learner_name,
            dataset_id,
            budget,
            stability_penalty,
            metric,
            checkpoint_evaluations,
        )
        selected = ()
        trajectory = []
        while len(selected) < train_X.shape[1]:
            proposals = [
                selected + (j,) for j in range(train_X.shape[1]) if j not in selected
            ]
            if not evaluator.can_evaluate(proposals):
                break
            scores = [evaluator.evaluate(s) for s in proposals]
            selected = proposals[
                min(
                    range(len(proposals)),
                    key=lambda i: (-scores[i], tuple(sorted(proposals[i]))),
                )
            ]
            trajectory.append(evaluator.trajectory_step(selected))
        return SearchResult(
            evaluator.candidates(self.name),
            len(evaluator.cache),
            evaluator.cache_hits,
            "completed" if len(selected) == train_X.shape[1] else "budget_exhausted",
            tuple(evaluator.checkpoints),
            trajectory=tuple(trajectory),
        )


class SFFSSelector:
    name = "sffs"

    def search(
        self,
        train_X,
        train_y,
        evaluation_X,
        evaluation_y,
        learner_name,
        dataset_id,
        budget=10_000,
        stability_penalty=0.0,
        metric="balanced_accuracy",
        checkpoint_evaluations=(),
    ):
        evaluator = BudgetedHoldout(
            train_X,
            train_y,
            evaluation_X,
            evaluation_y,
            learner_name,
            dataset_id,
            budget,
            stability_penalty,
            metric,
            checkpoint_evaluations,
        )
        selected = ()
        trajectory = []
        while len(selected) < train_X.shape[1]:
            proposals = [
                selected + (j,) for j in range(train_X.shape[1]) if j not in selected
            ]
            if not evaluator.can_evaluate(proposals):
                break
            scores = [evaluator.evaluate(s) for s in proposals]
            selected = proposals[
                min(
                    range(len(proposals)),
                    key=lambda i: (-scores[i], tuple(sorted(proposals[i]))),
                )
            ]
            trajectory.append(evaluator.trajectory_step(selected))
            while len(selected) > 2:
                removals = [
                    tuple(j for j in selected if j != drop) for drop in selected
                ]
                if not evaluator.can_evaluate(removals):
                    return SearchResult(
                        evaluator.candidates(self.name),
                        len(evaluator.cache),
                        evaluator.cache_hits,
                        "budget_exhausted",
                        tuple(evaluator.checkpoints),
                        trajectory=tuple(trajectory),
                    )
                previous = evaluator.archive.get(len(selected) - 1)
                scores = [evaluator.evaluate(s) for s in removals]
                best = removals[
                    min(range(len(removals)), key=lambda i: (-scores[i], removals[i]))
                ]
                if (
                    previous is not None
                    and evaluator.cache[tuple(sorted(best))] <= previous[1]
                ):
                    break
                selected = best
                trajectory.append(evaluator.trajectory_step(selected))
        return SearchResult(
            evaluator.candidates(self.name),
            len(evaluator.cache),
            evaluator.cache_hits,
            "completed" if len(selected) == train_X.shape[1] else "budget_exhausted",
            tuple(evaluator.checkpoints),
            trajectory=tuple(trajectory),
        )


class RandomSearchSelector:
    """Uniform-over-cardinality random subsets with cached holdout evaluation."""

    name = "random_search"

    def search(
        self,
        train_X,
        train_y,
        evaluation_X,
        evaluation_y,
        learner_name,
        dataset_id,
        budget=10_000,
        stability_penalty=0.0,
        metric="balanced_accuracy",
        checkpoint_evaluations=(),
    ):
        evaluator = BudgetedHoldout(
            train_X,
            train_y,
            evaluation_X,
            evaluation_y,
            learner_name,
            dataset_id,
            budget,
            stability_penalty,
            metric,
            checkpoint_evaluations,
        )
        generator = np.random.default_rng(
            stable_seed(self.name, dataset_id, learner_name)
        )
        feature_count = train_X.shape[1]
        while len(evaluator.cache) < budget:
            cardinality = int(generator.integers(1, feature_count + 1))
            subset = tuple(
                sorted(
                    generator.choice(
                        feature_count, size=cardinality, replace=False
                    ).tolist()
                )
            )
            evaluator.evaluate(subset)
        return SearchResult(
            evaluator.candidates(self.name),
            len(evaluator.cache),
            evaluator.cache_hits,
            "budget_exhausted",
            tuple(evaluator.checkpoints),
        )


class LocalSearchSelector:
    """Steepest one-bit hill climbing with reproducible random restarts."""

    name = "local_search_restarts"

    def search(
        self,
        train_X,
        train_y,
        evaluation_X,
        evaluation_y,
        learner_name,
        dataset_id,
        budget=10_000,
        stability_penalty=0.0,
        metric="balanced_accuracy",
        checkpoint_evaluations=(),
    ):
        evaluator = BudgetedHoldout(
            train_X,
            train_y,
            evaluation_X,
            evaluation_y,
            learner_name,
            dataset_id,
            budget,
            stability_penalty,
            metric,
            checkpoint_evaluations,
        )
        generator = np.random.default_rng(
            stable_seed(self.name, dataset_id, learner_name)
        )
        p = train_X.shape[1]
        evaluation_limit = min(budget, (1 << p) - 1)
        partial_neighborhood_evaluations = 0
        while len(evaluator.cache) < evaluation_limit:
            size = int(generator.integers(1, p + 1))
            current = tuple(
                sorted(generator.choice(p, size=size, replace=False).tolist())
            )
            current_score = evaluator.evaluate(current)
            while len(evaluator.cache) < evaluation_limit:
                selected = set(current)
                neighbors = [
                    tuple(sorted(selected | {j})) for j in range(p) if j not in selected
                ]
                neighbors += [
                    tuple(x for x in current if x != j)
                    for j in current
                    if len(current) > 1
                ]
                if not evaluator.can_evaluate(neighbors):
                    unseen = [
                        neighbor for neighbor in neighbors
                        if neighbor not in evaluator.cache
                    ]
                    remaining = evaluation_limit - len(evaluator.cache)
                    sampled = generator.choice(
                        len(unseen), size=remaining, replace=False
                    )
                    for index in sampled:
                        evaluator.evaluate(unseen[index])
                    partial_neighborhood_evaluations = remaining
                    break
                scores = [evaluator.evaluate(neighbor) for neighbor in neighbors]
                best_index = min(
                    range(len(neighbors)), key=lambda i: (-scores[i], neighbors[i])
                )
                if scores[best_index] <= current_score:
                    break
                current, current_score = neighbors[best_index], scores[best_index]
        stop_reason = (
            "budget_exhausted"
            if len(evaluator.cache) == budget
            else "search_space_exhausted"
        )
        return SearchResult(
            evaluator.candidates(self.name),
            len(evaluator.cache),
            evaluator.cache_hits,
            stop_reason,
            tuple(evaluator.checkpoints),
            diagnostics={
                "partial_neighborhood_evaluations": partial_neighborhood_evaluations
            },
        )


class SBSSelector:
    """Sequential backward selection with strict greedy deletion."""

    name = "sbs"

    def search(
        self,
        train_X,
        train_y,
        evaluation_X,
        evaluation_y,
        learner_name,
        dataset_id,
        budget=10_000,
        stability_penalty=0.0,
        metric="balanced_accuracy",
        checkpoint_evaluations=(),
    ):
        evaluator = BudgetedHoldout(
            train_X,
            train_y,
            evaluation_X,
            evaluation_y,
            learner_name,
            dataset_id,
            budget,
            stability_penalty,
            metric,
            checkpoint_evaluations,
        )
        selected = tuple(range(train_X.shape[1]))
        evaluator.evaluate(selected)
        trajectory = [evaluator.trajectory_step(selected)]
        while len(selected) > 1:
            proposals = [
                tuple(index for index in selected if index != removed)
                for removed in selected
            ]
            if not evaluator.can_evaluate(proposals):
                break
            scores = [evaluator.evaluate(candidate) for candidate in proposals]
            selected = proposals[
                min(
                    range(len(proposals)),
                    key=lambda index: (-scores[index], proposals[index]),
                )
            ]
            trajectory.append(evaluator.trajectory_step(selected))
        reason = "completed" if len(selected) == 1 else "budget_exhausted"
        return SearchResult(
            evaluator.candidates(self.name),
            len(evaluator.cache),
            evaluator.cache_hits,
            reason,
            tuple(evaluator.checkpoints),
            trajectory=tuple(trajectory),
        )


class SBFSSelector:
    """Sequential backward floating selection with cardinality improvement checks."""

    name = "sbfs"

    def search(
        self,
        train_X,
        train_y,
        evaluation_X,
        evaluation_y,
        learner_name,
        dataset_id,
        budget=10_000,
        stability_penalty=0.0,
        metric="balanced_accuracy",
        checkpoint_evaluations=(),
    ):
        evaluator = BudgetedHoldout(
            train_X,
            train_y,
            evaluation_X,
            evaluation_y,
            learner_name,
            dataset_id,
            budget,
            stability_penalty,
            metric,
            checkpoint_evaluations,
        )
        feature_count = train_X.shape[1]
        selected = tuple(range(feature_count))
        evaluator.evaluate(selected)
        trajectory = [evaluator.trajectory_step(selected)]
        best_by_size = {feature_count: evaluator.cache[selected]}

        while len(selected) > 1:
            removals = [
                tuple(index for index in selected if index != removed)
                for removed in selected
            ]
            if not evaluator.can_evaluate(removals):
                break
            removal_scores = [evaluator.evaluate(candidate) for candidate in removals]
            selected = removals[
                min(
                    range(len(removals)),
                    key=lambda index: (-removal_scores[index], removals[index]),
                )
            ]
            trajectory.append(evaluator.trajectory_step(selected))
            best_by_size[len(selected)] = max(
                best_by_size.get(len(selected), -np.inf), evaluator.cache[selected]
            )

            while len(selected) < feature_count:
                selected_set = set(selected)
                additions = [
                    tuple(sorted((*selected, index)))
                    for index in range(feature_count)
                    if index not in selected_set
                ]
                if not evaluator.can_evaluate(additions):
                    return SearchResult(
                        evaluator.candidates(self.name),
                        len(evaluator.cache),
                        evaluator.cache_hits,
                        "budget_exhausted",
                        tuple(evaluator.checkpoints),
                        trajectory=tuple(trajectory),
                    )
                addition_scores = [
                    evaluator.evaluate(candidate) for candidate in additions
                ]
                best_index = min(
                    range(len(additions)),
                    key=lambda index: (-addition_scores[index], additions[index]),
                )
                candidate = additions[best_index]
                candidate_size = len(candidate)
                if evaluator.cache[candidate] <= best_by_size.get(
                    candidate_size, -np.inf
                ):
                    break
                selected = candidate
                trajectory.append(evaluator.trajectory_step(selected))
                best_by_size[candidate_size] = evaluator.cache[candidate]

        reason = "completed" if len(selected) == 1 else "budget_exhausted"
        return SearchResult(
            evaluator.candidates(self.name),
            len(evaluator.cache),
            evaluator.cache_hits,
            reason,
            tuple(evaluator.checkpoints),
            trajectory=tuple(trajectory),
        )


def _non_dominated_fronts(subsets, evaluator):
    """Return NSGA-II fronts for maximum optimization BA and minimum cardinality."""
    dominates = [[] for _ in subsets]
    dominated_by = [0 for _ in subsets]
    scores = [evaluator.cache[subset] for subset in subsets]
    for left in range(len(subsets)):
        for right in range(left + 1, len(subsets)):
            left_dominates = (
                scores[left] >= scores[right]
                and len(subsets[left]) <= len(subsets[right])
                and (
                    scores[left] > scores[right]
                    or len(subsets[left]) < len(subsets[right])
                )
            )
            right_dominates = (
                scores[right] >= scores[left]
                and len(subsets[right]) <= len(subsets[left])
                and (
                    scores[right] > scores[left]
                    or len(subsets[right]) < len(subsets[left])
                )
            )
            if left_dominates:
                dominates[left].append(right)
                dominated_by[right] += 1
            elif right_dominates:
                dominates[right].append(left)
                dominated_by[left] += 1
    fronts = []
    current = [index for index, count in enumerate(dominated_by) if count == 0]
    while current:
        fronts.append(current)
        following = []
        for index in current:
            for dominated in dominates[index]:
                dominated_by[dominated] -= 1
                if dominated_by[dominated] == 0:
                    following.append(dominated)
        current = following
    return fronts


def _crowding_distances(front, subsets, evaluator):
    """Calculate NSGA-II crowding distance within one Pareto front."""
    distances = {index: 0.0 for index in front}
    for objective in (
        lambda index: evaluator.cache[subsets[index]],
        lambda index: len(subsets[index]),
    ):
        ordered = sorted(front, key=lambda index: (objective(index), subsets[index]))
        distances[ordered[0]] = float("inf")
        distances[ordered[-1]] = float("inf")
        lower, upper = objective(ordered[0]), objective(ordered[-1])
        if upper == lower:
            continue
        for position in range(1, len(ordered) - 1):
            index = ordered[position]
            if not np.isinf(distances[index]):
                distances[index] += (
                    objective(ordered[position + 1]) - objective(ordered[position - 1])
                ) / (upper - lower)
    return distances


class NSGA2Selector:
    """Dependency-free binary NSGA-II under the common cached holdout budget."""

    name = "nsga2"

    def __init__(self, population_size=100):
        if population_size < 2:
            raise ValueError("population_size must be at least 2")
        self.population_size = population_size
        self.configuration = {
            "population_size": population_size,
            "parent_selection": "binary_tournament",
            "crossover": "uniform_per_bit_always",
            "mutation": "independent_bit_flip",
            "mutation_probability": "1/p",
        }

    @staticmethod
    def _random_subset(generator, feature_count):
        size = int(generator.integers(1, feature_count + 1))
        return tuple(
            sorted(generator.choice(feature_count, size=size, replace=False).tolist())
        )

    @staticmethod
    def _rank_and_crowding(population, evaluator):
        fronts = _non_dominated_fronts(population, evaluator)
        ranks = {}
        crowding = {}
        for rank, front in enumerate(fronts):
            ranks.update({index: rank for index in front})
            crowding.update(_crowding_distances(front, population, evaluator))
        return ranks, crowding

    @staticmethod
    def _survivors(population, size, evaluator):
        chosen = []
        for front in _non_dominated_fronts(population, evaluator):
            if len(chosen) + len(front) <= size:
                chosen.extend(front)
                continue
            crowding = _crowding_distances(front, population, evaluator)
            chosen.extend(
                sorted(front, key=lambda index: (-crowding[index], population[index]))[
                    : size - len(chosen)
                ]
            )
            break
        return [population[index] for index in chosen]

    @staticmethod
    def _tournament(population, ranks, crowding, generator):
        left, right = generator.integers(len(population), size=2)
        winner = min(
            (int(left), int(right)),
            key=lambda index: (ranks[index], -crowding[index], population[index]),
        )
        return population[winner]

    def _child(self, left, right, feature_count, generator):
        left_mask = np.zeros(feature_count, dtype=bool)
        left_mask[list(left)] = True
        right_mask = np.zeros(feature_count, dtype=bool)
        right_mask[list(right)] = True
        child = np.where(generator.random(feature_count) < 0.5, left_mask, right_mask)
        child ^= generator.random(feature_count) < (1.0 / feature_count)
        if not np.any(child):
            child[int(generator.integers(feature_count))] = True
        return tuple(np.flatnonzero(child).tolist())

    def _parents(self, population, ranks, crowding, generator):
        return (
            self._tournament(population, ranks, crowding, generator),
            self._tournament(population, ranks, crowding, generator),
        )

    def _initial_population(self, X, y, evaluator, generator, feature_count):
        search_space = (
            (1 << feature_count) - 1 if feature_count <= 20 else evaluator.budget
        )
        target = min(self.population_size, evaluator.budget, search_space)
        population = []
        while len(population) < target:
            subset = self._random_subset(generator, feature_count)
            if subset not in evaluator.cache:
                evaluator.evaluate(subset)
                population.append(subset)
        return population

    def search(
        self,
        train_X,
        train_y,
        evaluation_X,
        evaluation_y,
        learner_name,
        dataset_id,
        budget=10_000,
        stability_penalty=0.0,
        metric="balanced_accuracy",
        checkpoint_evaluations=(),
    ):
        evaluator = BudgetedHoldout(
            train_X,
            train_y,
            evaluation_X,
            evaluation_y,
            learner_name,
            dataset_id,
            budget,
            stability_penalty,
            metric,
            checkpoint_evaluations,
        )
        generator = np.random.default_rng(
            stable_seed(self.name, dataset_id, learner_name)
        )
        p = train_X.shape[1]
        if getattr(self, "shared_anova_initialization", False):
            initialization_generator = np.random.default_rng(
                stable_seed("nsga2_anova_shared_initial_population", dataset_id)
            )
        else:
            initialization_generator = generator
        population = self._initial_population(
            train_X, train_y, evaluator, initialization_generator, p
        )
        initial_masks = np.zeros((len(population), p), dtype=np.uint8)
        for index, subset in enumerate(population):
            initial_masks[index, list(subset)] = 1
        diagnostics = {
            "initial_population_size": len(population),
            "initial_population_sha256": hashlib.sha256(
                initial_masks.tobytes()
            ).hexdigest(),
            "initialization": self.configuration.get(
                "initialization", "random_uniform_cardinality"
            ),
        }
        while len(evaluator.cache) < budget:
            ranks, crowding = self._rank_and_crowding(population, evaluator)
            offspring = []
            attempts = 0
            while len(offspring) < len(population) and attempts < 50 * len(population):
                child = self._child(
                    *self._parents(population, ranks, crowding, generator), p, generator
                )
                attempts += 1
                if child not in evaluator.cache and child not in offspring:
                    offspring.append(child)
            if not offspring:
                for _ in range(10_000):
                    child = self._random_subset(generator, p)
                    if child not in evaluator.cache:
                        offspring.append(child)
                        break
                if not offspring:
                    return SearchResult(
                        evaluator.candidates(self.name),
                        len(evaluator.cache),
                        evaluator.cache_hits,
                        "search_space_exhausted",
                        tuple(evaluator.checkpoints),
                    )
            remaining = budget - len(evaluator.cache)
            offspring = offspring[:remaining]
            for child in offspring:
                evaluator.evaluate(child)
            population = self._survivors(
                population + offspring,
                min(self.population_size, len(population) + len(offspring)),
                evaluator,
            )
        return SearchResult(
            evaluator.candidates(self.name),
            len(evaluator.cache),
            evaluator.cache_hits,
            "budget_exhausted",
            tuple(evaluator.checkpoints),
            diagnostics,
        )


def _unseen_subset(cache, feature_count, draw):
    """Draw a non-empty subset outside the cache or report an exhausted space."""
    if len(cache) >= (1 << feature_count) - 1:
        return None
    for _ in range(10_000):
        subset = draw()
        if subset not in cache:
            return subset

    # A stalled sampler can miss unseen masks. Among the first len(cache) + 1
    # non-empty binary masks at least one must still be available.
    seen = {sum(1 << int(index) for index in subset) for subset in cache}
    bits = next(mask for mask in range(1, len(cache) + 2) if mask not in seen)
    return tuple(index for index in range(feature_count) if bits & (1 << index))


class DifferentialEvolutionBinarySelector:
    """Binary DE/rand/1/bin using XOR differential mutation.

    The binary differential mask is ``parent2 XOR parent3``. Each differing
    bit is activated with probability ``F`` and XORed into parent1, followed
    by binomial crossover with the target. The evaluator provides the common
    score cache and best-subset-per-cardinality archive.
    """

    name = "de_rand1_bin"

    def __init__(
        self, population_size=100, differential_weight=0.5, crossover_rate=0.5
    ):
        if population_size < 4:
            raise ValueError("population_size must be at least 4")
        if not 0.0 <= differential_weight <= 1.0:
            raise ValueError("differential_weight must be in [0, 1]")
        if not 0.0 <= crossover_rate <= 1.0:
            raise ValueError("crossover_rate must be in [0, 1]")
        self.population_size = population_size
        self.differential_weight = differential_weight
        self.crossover_rate = crossover_rate
        self.configuration = {
            "population_size": population_size,
            "mutation": "xor_rand1",
            "F": differential_weight,
            "crossover": "binomial",
            "CR": crossover_rate,
        }

    @staticmethod
    def _random_subset(generator, feature_count):
        size = int(generator.integers(1, feature_count + 1))
        return tuple(
            sorted(generator.choice(feature_count, size=size, replace=False).tolist())
        )

    @staticmethod
    def _mask(subset, feature_count):
        mask = np.zeros(feature_count, dtype=bool)
        mask[list(subset)] = True
        return mask

    def _initial_population(self, train_X, train_y, generator, feature_count):
        population = []
        while len(population) < min(self.population_size, self._active_budget):
            subset = self._random_subset(generator, feature_count)
            if subset not in self._initial_seen:
                self._initial_seen.add(subset)
                population.append(subset)
        return population

    def _mutate_and_crossover(
        self, target, parent1, parent2, parent3, feature_count, generator
    ):
        p1 = self._mask(parent1, feature_count)
        p2 = self._mask(parent2, feature_count)
        p3 = self._mask(parent3, feature_count)
        differential = np.logical_xor(p2, p3)
        mutant = np.logical_xor(
            p1,
            differential & (generator.random(feature_count) < self.differential_weight),
        )
        target_mask = self._mask(target, feature_count)
        take_mutant = generator.random(feature_count) < self.crossover_rate
        take_mutant[int(generator.integers(feature_count))] = True
        child = np.where(take_mutant, mutant, target_mask)
        if not np.any(child):
            child[int(generator.integers(feature_count))] = True
        return tuple(np.flatnonzero(child).tolist())

    def _offspring(self, population, target_index, evaluator, generator):
        parent_indices = [
            index for index in range(len(population)) if index != target_index
        ]
        choices = generator.choice(parent_indices, size=3, replace=False)
        return self._mutate_and_crossover(
            population[target_index],
            population[int(choices[0])],
            population[int(choices[1])],
            population[int(choices[2])],
            len(evaluator.train_X[0]),
            generator,
        )

    def search(
        self,
        train_X,
        train_y,
        evaluation_X,
        evaluation_y,
        learner_name,
        dataset_id,
        budget=10_000,
        stability_penalty=0.0,
        metric="balanced_accuracy",
        checkpoint_evaluations=(),
    ):
        evaluator = BudgetedHoldout(
            train_X,
            train_y,
            evaluation_X,
            evaluation_y,
            learner_name,
            dataset_id,
            budget,
            stability_penalty,
            metric,
            checkpoint_evaluations,
        )
        generator = np.random.default_rng(
            stable_seed(getattr(self, "seed_name", self.name), dataset_id, learner_name)
        )
        p = train_X.shape[1]
        self._active_budget = min(budget, (1 << p) - 1)
        self._initial_seen = set()
        population = self._initial_population(train_X, train_y, generator, p)
        for subset in population:
            evaluator.evaluate(subset)
        stop_reason = "budget_exhausted"
        while len(evaluator.cache) < budget:
            evaluations_before_generation = len(evaluator.cache)
            next_population = list(population)
            for target_index, target in enumerate(population):
                if len(population) < 4:
                    break
                child = self._offspring(population, target_index, evaluator, generator)
                if len(evaluator.cache) >= budget and child not in evaluator.cache:
                    continue
                if evaluator.evaluate(child) > evaluator.cache[target]:
                    next_population[target_index] = child
            population = next_population
            if len(evaluator.cache) == evaluations_before_generation:
                subset = _unseen_subset(
                    evaluator.cache, p, lambda: self._random_subset(generator, p)
                )
                if subset is None:
                    stop_reason = "search_space_exhausted"
                    break
                evaluator.evaluate(subset)
        return SearchResult(
            evaluator.candidates(self.name),
            len(evaluator.cache),
            evaluator.cache_hits,
            stop_reason,
            tuple(evaluator.checkpoints),
        )


class GeneticAlgorithmBinarySelector:
    """Standard generational binary GA with tournament selection and elitism."""

    name = "genetic_algorithm"

    def __init__(self, population_size=100, mutation_rate=None, crossover_rate=0.5):
        if population_size < 2:
            raise ValueError("population_size must be at least 2")
        if not 0.0 <= crossover_rate <= 1.0:
            raise ValueError("crossover_rate must be in [0, 1]")
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.configuration = {
            "population_size": population_size,
            "initialization": "uniform_over_cardinality_without_replacement",
            "fitness": "mean_train_cv_balanced_accuracy",
            "parent_selection": "binary_tournament_with_replacement",
            "crossover": "uniform",
            "crossover_rate": crossover_rate,
            "mutation": "independent_bit_flip",
            "mutation_rate": "1/p_per_bit" if mutation_rate is None else mutation_rate,
            "replacement": "generational_with_best_individual_elitism",
            "empty_mask_repair": "random_singleton",
        }

    @staticmethod
    def _mask(subset, feature_count):
        mask = np.zeros(feature_count, dtype=bool)
        mask[list(subset)] = True
        return mask

    def search(
        self,
        train_X,
        train_y,
        evaluation_X,
        evaluation_y,
        learner_name,
        dataset_id,
        budget=10_000,
        stability_penalty=0.0,
        metric="balanced_accuracy",
        checkpoint_evaluations=(),
    ):
        evaluator = BudgetedHoldout(
            train_X,
            train_y,
            evaluation_X,
            evaluation_y,
            learner_name,
            dataset_id,
            budget,
            stability_penalty,
            metric,
            checkpoint_evaluations,
        )
        generator = np.random.default_rng(
            stable_seed(self.name, dataset_id, learner_name)
        )
        feature_count = train_X.shape[1]
        mutation_rate = (
            1.0 / feature_count if self.mutation_rate is None else self.mutation_rate
        )
        if not 0.0 <= mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be in [0, 1]")

        population = []
        while len(population) < min(self.population_size, budget):
            size = int(generator.integers(1, feature_count + 1))
            subset = tuple(
                sorted(
                    generator.choice(feature_count, size=size, replace=False).tolist()
                )
            )
            if subset not in population:
                population.append(subset)
                evaluator.evaluate(subset)

        def tournament():
            left, right = generator.integers(len(population), size=2)
            return min(
                (population[int(left)], population[int(right)]),
                key=lambda subset: (-evaluator.cache[subset], subset),
            )

        while len(evaluator.cache) < budget:
            elite = min(
                population, key=lambda subset: (-evaluator.cache[subset], subset)
            )
            next_population = [elite]
            children_seen = {elite}
            attempts = 0
            while len(next_population) < min(
                self.population_size, budget - len(evaluator.cache) + 1
            ):
                attempts += 1
                if attempts > self.population_size * 100:
                    break
                first = self._mask(tournament(), feature_count)
                second = self._mask(tournament(), feature_count)
                choose_first = generator.random(feature_count) < 0.5
                child = np.where(choose_first, first, second)
                mutate = generator.random(feature_count) < mutation_rate
                child = np.logical_xor(child, mutate)
                if not np.any(child):
                    child[int(generator.integers(feature_count))] = True
                subset = tuple(np.flatnonzero(child).tolist())
                if subset in evaluator.cache or subset in children_seen:
                    continue
                evaluator.evaluate(subset)
                children_seen.add(subset)
                next_population.append(subset)
                if len(evaluator.cache) >= budget:
                    break
            if len(next_population) == 1:
                # A finite search space or a converged population can exhaust
                # distinct offspring before the common evaluation budget.
                while len(evaluator.cache) < budget:
                    size = int(generator.integers(1, feature_count + 1))
                    subset = tuple(
                        sorted(
                            generator.choice(
                                feature_count, size=size, replace=False
                            ).tolist()
                        )
                    )
                    if subset not in evaluator.cache:
                        evaluator.evaluate(subset)
                break
            population = next_population

        return SearchResult(
            evaluator.candidates(self.name),
            len(evaluator.cache),
            evaluator.cache_hits,
            "budget_exhausted",
            tuple(evaluator.checkpoints),
        )


class DifferentialEvolutionPBestBinarySelector(DifferentialEvolutionBinarySelector):
    """DE/pbest/1/bin with the standard random initialization and shared budget."""

    name = "de_pbest1_bin"
    seed_name = DifferentialEvolutionBinarySelector.name

    def __init__(
        self,
        population_size=100,
        pbest_fraction=0.20,
        differential_weight=0.5,
        crossover_rate=0.5,
    ):
        super().__init__(population_size, differential_weight, crossover_rate)
        if not 0.0 < pbest_fraction <= 1.0:
            raise ValueError("pbest_fraction must be in (0, 1]")
        self.pbest_fraction = pbest_fraction
        self.configuration = {
            "population_size": population_size,
            "initialization": "same_uniform_over_cardinality_as_de_rand1_bin",
            "mutation": "xor_pbest1",
            "pbest_fraction": pbest_fraction,
            "F": differential_weight,
            "crossover": "binomial",
            "CR": crossover_rate,
            "replacement": "strict_score_improvement",
            "seed_stream": "de_rand1_bin",
        }

    def _offspring(self, population, target_index, evaluator, generator):
        ranked = sorted(
            range(len(population)),
            key=lambda index: (-evaluator.cache[population[index]], population[index]),
        )
        elite_count = max(1, int(np.ceil(self.pbest_fraction * len(population))))
        elite = [index for index in ranked[:elite_count] if index != target_index]
        if not elite:
            elite = ranked[:elite_count]
        base_index = int(generator.choice(elite))
        donor_pool = [
            index
            for index in range(len(population))
            if index not in {target_index, base_index}
        ]
        first, second = generator.choice(donor_pool, size=2, replace=False)
        pbest = self._mask(population[base_index], len(evaluator.train_X[0]))
        first_mask = self._mask(population[int(first)], len(evaluator.train_X[0]))
        second_mask = self._mask(population[int(second)], len(evaluator.train_X[0]))
        differential = np.logical_xor(first_mask, second_mask)
        mutant = np.logical_xor(
            pbest,
            differential & (generator.random(len(pbest)) < self.differential_weight),
        )
        target = self._mask(population[target_index], len(pbest))
        take_mutant = generator.random(len(pbest)) < self.crossover_rate
        take_mutant[int(generator.integers(len(pbest)))] = True
        child = np.where(take_mutant, mutant, target)
        if not np.any(child):
            child[int(generator.integers(len(child)))] = True
        return tuple(np.flatnonzero(child).tolist())


class DifferentialEvolutionBestBinarySelector(DifferentialEvolutionBinarySelector):
    """DE/best/1/bin: use the current best individual as mutation base."""

    name = "de_best1_bin"
    seed_name = DifferentialEvolutionBinarySelector.name

    def __init__(
        self, population_size=100, differential_weight=0.5, crossover_rate=0.5
    ):
        super().__init__(population_size, differential_weight, crossover_rate)
        self.configuration = {
            "population_size": population_size,
            "initialization": "same_uniform_over_cardinality_as_de_rand1_bin",
            "mutation": "xor_best1",
            "F": differential_weight,
            "crossover": "binomial",
            "CR": crossover_rate,
            "replacement": "strict_score_improvement",
            "seed_stream": "de_rand1_bin",
        }

    def _offspring(self, population, target_index, evaluator, generator):
        best_index = min(
            range(len(population)),
            key=lambda index: (-evaluator.cache[population[index]], population[index]),
        )
        donor_pool = [
            index
            for index in range(len(population))
            if index not in {target_index, best_index}
        ]
        first, second = generator.choice(donor_pool, size=2, replace=False)
        feature_count = len(evaluator.train_X[0])
        best = self._mask(population[best_index], feature_count)
        first_mask = self._mask(population[int(first)], feature_count)
        second_mask = self._mask(population[int(second)], feature_count)
        differential = np.logical_xor(first_mask, second_mask)
        mutant = np.logical_xor(
            best,
            differential & (generator.random(feature_count) < self.differential_weight),
        )
        target = self._mask(population[target_index], feature_count)
        take_mutant = generator.random(feature_count) < self.crossover_rate
        take_mutant[int(generator.integers(feature_count))] = True
        child = np.where(take_mutant, mutant, target)
        if not np.any(child):
            child[int(generator.integers(feature_count))] = True
        return tuple(np.flatnonzero(child).tolist())


class DichotomousBinaryDifferentialEvolutionSelector(
    DifferentialEvolutionBinarySelector
):
    """DBDE of Peng et al. (2016), adapted to the shared evaluation budget.

    The donor is formed component-wise from two parents: agreeing components
    are copied and disagreeing components are sampled uniformly.  Its
    dichotomous crossover uses a separate rate for these two cases.  The
    original algorithm has no forced donor component; only the benchmark-wide
    non-empty-mask repair is applied here.
    """

    name = "dbde_peng2016"

    def __init__(
        self,
        population_size=100,
        agreeing_crossover_rate=0.2,
        differing_crossover_rate=0.5,
    ):
        super().__init__(
            population_size=population_size, differential_weight=0.5, crossover_rate=0.5
        )
        self.agreeing_crossover_rate = float(agreeing_crossover_rate)
        self.differing_crossover_rate = float(differing_crossover_rate)
        if not (
            0.0 <= self.agreeing_crossover_rate <= 1.0
            and 0.0 <= self.differing_crossover_rate <= 1.0
        ):
            raise ValueError("DBDE crossover rates must be in [0, 1]")
        self.configuration = {
            "reference": "Peng_et_al_2016_DBDE",
            "population_size": population_size,
            "initialization": "uniform_over_cardinality_distinct_masks",
            "mutation": "two_parent_dichotomous_binary_donor",
            "donor_when_parents_agree": "copy_parent_bit",
            "donor_when_parents_differ": "Bernoulli_0.5",
            "crossover": "dichotomous_binomial_without_forced_donor_bit",
            "CR_agreeing_bits": self.agreeing_crossover_rate,
            "CR_differing_bits": self.differing_crossover_rate,
            "replacement": "strict_score_improvement",
            "empty_trial_repair": "random_singleton",
            "budget_accounting": "unique_evaluated_subsets_including_initialisation",
        }

    def _offspring(self, population, target_index, evaluator, generator):
        donor_indices = [
            index for index in range(len(population)) if index != target_index
        ]
        first, second = generator.choice(donor_indices, size=2, replace=False)
        feature_count = len(evaluator.train_X[0])
        left = self._mask(population[int(first)], feature_count)
        right = self._mask(population[int(second)], feature_count)
        agreeing = left == right
        mutant = np.where(agreeing, left, generator.random(feature_count) < 0.5)
        target = self._mask(population[target_index], feature_count)
        rates = np.where(
            agreeing, self.agreeing_crossover_rate, self.differing_crossover_rate
        )
        child = np.where(generator.random(feature_count) < rates, mutant, target)
        if not np.any(child):
            child[int(generator.integers(feature_count))] = True
        return tuple(np.flatnonzero(child).tolist())


class BinaryJADESelector(DifferentialEvolutionBinarySelector):
    """Binary JADE after Pereira et al. (2019), under the common protocol.

    JADE's real-valued current-to-pbest/1 evolution is retained.  Candidate
    coordinates are mapped to binary masks through the S2 sigmoid transfer
    function, then evaluated by the common cached wrapper objective.  The
    benchmark adaptation fixes population size to 100 and stops at 10,000
    *distinct masks*, rather than the paper's generation limit.
    """

    name = "binary_jade_pereira2019"

    def __init__(
        self,
        population_size=100,
        pbest_fraction=0.05,
        adaptation_rate=0.1,
        initial_mu_cr=0.5,
        initial_mu_f=0.5,
    ):
        if population_size < 4:
            raise ValueError("population_size must be at least 4")
        if not 0.0 < pbest_fraction <= 1.0:
            raise ValueError("pbest_fraction must be in (0, 1]")
        self.population_size = int(population_size)
        self.pbest_fraction = float(pbest_fraction)
        self.adaptation_rate = float(adaptation_rate)
        self.initial_mu_cr = float(initial_mu_cr)
        self.initial_mu_f = float(initial_mu_f)
        self.configuration = {
            "reference": "Pereira_et_al_2019_binary_JADE",
            "population_size": self.population_size,
            "continuous_initialisation": "iid_uniform_minus1_to_1",
            "binary_transfer": "S2_sigmoid_then_Bernoulli_threshold",
            "mutation": "current_to_pbest_1_with_external_archive",
            "pbest_fraction": self.pbest_fraction,
            "CR_sampling": "Normal(mu_CR,0.1)_clipped_to_0_1",
            "F_sampling": "Cauchy(mu_F,0.1)_resample_positive_clip_at_1",
            "initial_mu_CR": self.initial_mu_cr,
            "initial_mu_F": self.initial_mu_f,
            "parameter_adaptation": "JADE_c=0.1; arithmetic_CR_and_Lehmer_F_success_means",
            "replacement": "strict_score_improvement",
            "external_archive_maximum_size": self.population_size,
            "empty_trial_repair": "random_singleton",
            "budget_accounting": "unique_evaluated_subsets_including_initialisation",
        }

    @staticmethod
    def _to_subset(vector, generator):
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(vector, -50.0, 50.0)))
        mask = probabilities > generator.random(len(vector))
        if not np.any(mask):
            mask[int(generator.integers(len(mask)))] = True
        return tuple(np.flatnonzero(mask).tolist())

    @staticmethod
    def _sample_f(generator, mu_f):
        # JADE resamples non-positive Cauchy draws and caps values above one.
        for _ in range(10_000):
            value = mu_f + 0.1 * generator.standard_cauchy()
            if value > 0.0:
                return float(min(value, 1.0))
        return 1.0

    def search(
        self,
        train_X,
        train_y,
        evaluation_X,
        evaluation_y,
        learner_name,
        dataset_id,
        budget=10_000,
        stability_penalty=0.0,
        metric="balanced_accuracy",
        checkpoint_evaluations=(),
    ):
        evaluator = BudgetedHoldout(
            train_X,
            train_y,
            evaluation_X,
            evaluation_y,
            learner_name,
            dataset_id,
            budget,
            stability_penalty,
            metric,
            checkpoint_evaluations,
        )
        generator = np.random.default_rng(
            stable_seed(self.name, dataset_id, learner_name)
        )
        feature_count = train_X.shape[1]
        positions = generator.uniform(
            -1.0, 1.0, size=(self.population_size, feature_count)
        )
        masks = [self._to_subset(position, generator) for position in positions]
        scores = [evaluator.evaluate(mask) for mask in masks]
        external_archive = []
        mu_cr, mu_f = self.initial_mu_cr, self.initial_mu_f
        diagnostics = {
            "generation_count": 0,
            "successful_trials": 0,
            "initial_mu_CR": mu_cr,
            "initial_mu_F": mu_f,
        }

        while len(evaluator.cache) < budget:
            diagnostics["generation_count"] += 1
            next_positions = positions.copy()
            next_masks = list(masks)
            next_scores = list(scores)
            successful_cr, successful_f = [], []
            made_progress = False
            ordered = sorted(
                range(len(scores)), key=lambda index: (-scores[index], masks[index])
            )
            pbest_count = max(2, int(np.ceil(self.pbest_fraction * len(scores))))
            pbest_pool = ordered[:pbest_count]
            for target_index in range(len(scores)):
                if len(evaluator.cache) >= budget:
                    break
                cr = float(np.clip(generator.normal(mu_cr, 0.1), 0.0, 1.0))
                f = self._sample_f(generator, mu_f)
                pbest_index = int(generator.choice(pbest_pool))
                available_r1 = [
                    index for index in range(len(scores)) if index != target_index
                ]
                r1_index = int(generator.choice(available_r1))
                pool = [
                    positions[index]
                    for index in range(len(scores))
                    if index not in {target_index, r1_index}
                ]
                pool.extend(external_archive)
                r2 = pool[int(generator.integers(len(pool)))]
                mutant = (
                    positions[target_index]
                    + f * (positions[pbest_index] - positions[target_index])
                    + f * (positions[r1_index] - r2)
                )
                crossover = generator.random(feature_count) < cr
                crossover[int(generator.integers(feature_count))] = True
                trial_position = np.where(crossover, mutant, positions[target_index])
                trial_mask = self._to_subset(trial_position, generator)
                before = len(evaluator.cache)
                trial_score = evaluator.evaluate(trial_mask)
                made_progress = made_progress or len(evaluator.cache) > before
                if trial_score > scores[target_index]:
                    external_archive.append(positions[target_index].copy())
                    next_positions[target_index] = trial_position
                    next_masks[target_index] = trial_mask
                    next_scores[target_index] = trial_score
                    successful_cr.append(cr)
                    successful_f.append(f)
            positions, masks, scores = next_positions, next_masks, next_scores
            if len(external_archive) > self.population_size:
                keep = generator.choice(
                    len(external_archive), size=self.population_size, replace=False
                )
                external_archive = [external_archive[int(index)] for index in keep]
            if successful_cr:
                mu_cr = (
                    1.0 - self.adaptation_rate
                ) * mu_cr + self.adaptation_rate * float(np.mean(successful_cr))
                denominator = float(np.sum(successful_f))
                lehmer = float(np.sum(np.square(successful_f)) / denominator)
                mu_f = (
                    1.0 - self.adaptation_rate
                ) * mu_f + self.adaptation_rate * lehmer
                diagnostics["successful_trials"] += len(successful_cr)
            if len(evaluator.cache) < budget and not made_progress:
                # Mapping a continuous trial can revisit a cached mask.  Draw
                # a fresh position only to reach the shared unique-mask budget.
                for _ in range(10_000):
                    subset = self._to_subset(
                        generator.uniform(-1.0, 1.0, feature_count), generator
                    )
                    if subset not in evaluator.cache:
                        evaluator.evaluate(subset)
                        break
        diagnostics.update(
            {
                "final_mu_CR": mu_cr,
                "final_mu_F": mu_f,
                "external_archive_size": len(external_archive),
            }
        )
        return SearchResult(
            evaluator.candidates(self.name),
            len(evaluator.cache),
            evaluator.cache_hits,
            "budget_exhausted",
            tuple(evaluator.checkpoints),
            diagnostics,
        )


class TideSelector:
    """TiDE (Tournament in Differential Evolution) under the shared budget.

    This is a small protocol adapter for TiDE commit
    ``834ff16e6ebc476d0919f312ff00218faa8cd8a2``.  It retains TiDE's default
    ANOVA and SFS seeds, tournament mutation, adaptive-Beta crossover, and
    entropy restart.  Its upstream time/generation stopping rule is replaced
    by this project's cached unique-subset budget so it can be compared fairly
    with the other wrappers.
    """

    name = "tide"
    upstream_commit = "834ff16e6ebc476d0919f312ff00218faa8cd8a2"

    def __init__(
        self,
        population_size=100,
        gamma=0.8,
        entropy_threshold=0.05,
        use_filter_init=True,
        entropy_restart=True,
        crossover_mode="adaptive_beta",
        fixed_crossover_rate=0.4,
        tournament_mutation=True,
        random_seed_name=None,
        use_anova_seed=None,
        use_sfs_seed=None,
        accept_equal_scores=True,
        mutation_mode="tide",
        fixed_beta_parameters=(2.4, 3.6),
        fixed_tournament_size=None,
    ):
        if population_size < 4:
            raise ValueError("population_size must be at least 4")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        self.population_size = population_size
        self.gamma = gamma
        self.entropy_threshold = entropy_threshold
        if crossover_mode not in {"adaptive_beta", "fixed", "fixed_beta"}:
            raise ValueError("invalid crossover_mode")
        if not 0.0 <= fixed_crossover_rate <= 1.0:
            raise ValueError("fixed_crossover_rate must be in [0, 1]")
        self.use_filter_init = bool(use_filter_init)
        self.use_anova_seed = (
            self.use_filter_init if use_anova_seed is None else bool(use_anova_seed)
        )
        self.use_sfs_seed = (
            self.use_filter_init if use_sfs_seed is None else bool(use_sfs_seed)
        )
        self.entropy_restart = bool(entropy_restart)
        self.crossover_mode = crossover_mode
        self.fixed_crossover_rate = float(fixed_crossover_rate)
        self.tournament_mutation = bool(tournament_mutation)
        self.accept_equal_scores = bool(accept_equal_scores)
        self.mutation_mode = mutation_mode
        self.fixed_beta_parameters = tuple(map(float, fixed_beta_parameters))
        self.fixed_tournament_size = fixed_tournament_size
        if mutation_mode not in {"tide", "xor"} or (
            fixed_tournament_size is not None and fixed_tournament_size < 2
        ):
            raise ValueError("invalid TiDE variant configuration")
        self.random_seed_name = random_seed_name or self.name
        self.configuration = {
            "upstream": "https://github.com/thibaultanani/TiDE",
            "upstream_commit": self.upstream_commit,
            "population_size": population_size,
            "filter_init": "anova_fast_ranking" if self.use_anova_seed else "none",
            "sfs_init": "sfs" if self.use_sfs_seed else "none",
            "gamma": gamma,
            "crossover": (
                "adaptive_beta"
                if crossover_mode == "adaptive_beta"
                else f"fixed_cr_{self.fixed_crossover_rate:g}"
            ),
            "mutation": (
                "tide_tournament_differential"
                if self.tournament_mutation
                else "random_guided_differential"
            ),
            "entropy_restart": self.entropy_restart,
            "entropy_threshold": entropy_threshold,
            "accept_equal_scores": self.accept_equal_scores,
            "mutation_mode": mutation_mode,
            "budget_accounting": "unique_evaluated_subsets_including_initialisation",
        }

    @staticmethod
    def _indices(mask):
        return tuple(np.flatnonzero(mask).tolist())

    @staticmethod
    def _entropy(population):
        probabilities = np.clip(
            np.asarray(population, dtype=bool).mean(axis=0), 1e-12, 1 - 1e-12
        )
        return float(
            np.mean(
                -(
                    probabilities * np.log2(probabilities)
                    + (1 - probabilities) * np.log2(1 - probabilities)
                )
            )
        )

    @staticmethod
    def _random_population(generator, count, feature_count):
        # This is TiDE's helper.create_population: a per-individual Bernoulli
        # threshold, rather than uniform sampling over cardinality.
        thresholds = generator.random((count, 1))
        return (generator.random((count, feature_count)) < thresholds).astype(bool)

    @staticmethod
    def _nonempty(mask, generator):
        if not np.any(mask):
            mask = mask.copy()
            mask[int(generator.integers(len(mask)))] = True
        return mask

    def _evaluate_mask(self, evaluator, mask, generator):
        mask = self._nonempty(np.asarray(mask, dtype=bool), generator)
        subset = self._indices(mask)
        return mask, evaluator.evaluate(subset)

    def _random_subset(self, generator, feature_count):
        mask = self._random_population(generator, 1, feature_count)[0]
        return self._indices(self._nonempty(mask, generator))

    def _anova_seed(self, train_X, train_y, evaluator, generator):
        """TiDE's default fast ranking seed, evaluated with the common CV."""
        ranking = AnovaSelector().rank_features(train_X, train_y)
        best_score, best_mask = -np.inf, None
        for size in range(1, train_X.shape[1] + 1):
            if len(evaluator.cache) >= evaluator.budget:
                break
            mask = np.zeros(train_X.shape[1], dtype=bool)
            mask[ranking[:size]] = True
            mask, candidate_score = self._evaluate_mask(evaluator, mask, generator)
            if candidate_score > best_score:
                best_score, best_mask = candidate_score, mask
        return best_mask

    def _sfs_seed(self, feature_count, evaluator, generator):
        """TiDE's ForwardSelection seed (strict global improvements only)."""
        selected = ()
        best_score, best_mask = -np.inf, None
        while len(selected) < feature_count:
            proposals = [
                selected + (feature,)
                for feature in range(feature_count)
                if feature not in selected
            ]
            if not evaluator.can_evaluate(proposals):
                break
            prior_best, chosen_feature = best_score, None
            for proposal in proposals:
                score = evaluator.evaluate(proposal)
                if score > best_score:
                    best_score = score
                    best_mask = np.isin(np.arange(feature_count), proposal)
                    chosen_feature = proposal[-1]
            # ForwardSelection only adds a variable if that candidate is a
            # strict improvement over all earlier forward candidates.
            if chosen_feature is None or best_score <= prior_best:
                break
            selected = selected + (chosen_feature,)
        if best_mask is None:
            return None
        return self._nonempty(np.asarray(best_mask, dtype=bool), generator)

    def _tournament(self, scores, entropy, generator, current):
        """Select a guide from the population excluding the target mask."""
        proportion = (1 - entropy) * (1 - self.gamma) + self.gamma
        eligible = [index for index in range(len(scores)) if index != current]
        count = min(
            len(eligible),
            self.fixed_tournament_size or max(2, int(len(scores) * proportion)),
        )
        if hasattr(self, "_tournament_sizes"):
            self._tournament_sizes.append(count)
        choices = generator.choice(eligible, size=count, replace=False)
        maximum = max(scores[index] for index in choices)
        tied = [int(index) for index in choices if scores[index] == maximum]
        return int(generator.choice(tied))

    def _trial(self, population, scores, current, entropy, generator):
        feature_count = population.shape[1]
        if self.tournament_mutation:
            guiding = self._tournament(scores, entropy, generator, current)
        else:
            guiding = int(
                generator.choice(
                    [index for index in range(len(population)) if index != current]
                )
            )
        choices = generator.choice(
            [
                index
                for index in range(len(population))
                if index != current and index != guiding
            ],
            size=2,
            replace=False,
        )
        first, second, third = (
            population[guiding],
            population[int(choices[0])],
            population[int(choices[1])],
        )
        if self.mutation_mode == "tide":
            mutant = np.where(second == third, first, second)
        else:
            differential = np.logical_xor(second, third)
            mutant = np.logical_xor(
                first, differential & (generator.random(feature_count) < 0.5)
            )
        score = max(scores[current], 0.0)
        crossover = (
            generator.beta((2 - score) * 2, (1 + score) * 2)
            if self.crossover_mode == "adaptive_beta"
            else (
                generator.beta(*self.fixed_beta_parameters)
                if self.crossover_mode == "fixed_beta"
                else self.fixed_crossover_rate
            )
        )
        points = generator.random(feature_count) <= crossover
        points[int(generator.integers(feature_count))] = True
        return self._nonempty(np.where(points, mutant, population[current]), generator)

    def search(
        self,
        train_X,
        train_y,
        evaluation_X,
        evaluation_y,
        learner_name,
        dataset_id,
        budget=10_000,
        stability_penalty=0.0,
        metric="balanced_accuracy",
        checkpoint_evaluations=(),
    ):
        evaluator = BudgetedHoldout(
            train_X,
            train_y,
            evaluation_X,
            evaluation_y,
            learner_name,
            dataset_id,
            budget,
            stability_penalty,
            metric,
            checkpoint_evaluations,
        )
        generator = np.random.default_rng(
            stable_seed(self.random_seed_name, dataset_id, learner_name)
        )
        feature_count = train_X.shape[1]
        anova_seed = (
            self._anova_seed(train_X, train_y, evaluator, generator)
            if self.use_anova_seed
            else None
        )
        sfs_seed = (
            self._sfs_seed(feature_count, evaluator, generator)
            if self.use_sfs_seed
            else None
        )
        if len(evaluator.cache) >= budget:
            return SearchResult(
                evaluator.candidates(self.name),
                len(evaluator.cache),
                evaluator.cache_hits,
                "budget_exhausted_during_initialisation",
                tuple(evaluator.checkpoints),
            )

        population = self._random_population(
            generator, self.population_size, feature_count
        )
        if anova_seed is not None:
            population[0] = anova_seed
        if sfs_seed is not None:
            population[1] = sfs_seed
        scores = []
        for index, mask in enumerate(population):
            if len(evaluator.cache) >= budget:
                break
            repaired_mask, score = self._evaluate_mask(evaluator, mask, generator)
            population[index] = repaired_mask
            scores.append(score)
        population = population[: len(scores)]
        if len(population) < 4:
            return SearchResult(
                evaluator.candidates(self.name),
                len(evaluator.cache),
                evaluator.cache_hits,
                "budget_exhausted_during_initialisation",
                tuple(evaluator.checkpoints),
            )

        self._tournament_sizes = []
        diagnostics = {
            "restart_count": 0,
            "stagnation_evaluations": 0,
            "generation_count": 0,
            "entropy_min": float("inf"),
            "entropy_sum": 0.0,
        }
        stop_reason = "budget_exhausted"
        while len(evaluator.cache) < budget:
            evaluations_before_generation = len(evaluator.cache)
            entropy = self._entropy(population)
            diagnostics["generation_count"] += 1
            diagnostics["entropy_min"] = min(diagnostics["entropy_min"], entropy)
            diagnostics["entropy_sum"] += entropy
            for current in range(len(population)):
                if len(evaluator.cache) >= budget:
                    break
                trial = self._trial(population, scores, current, entropy, generator)
                trial, trial_score = self._evaluate_mask(evaluator, trial, generator)
                accepted = (
                    trial_score >= scores[current]
                    if self.accept_equal_scores
                    else trial_score > scores[current]
                )
                if accepted:
                    population[current], scores[current] = trial, trial_score
            if (
                self.entropy_restart
                and self._entropy(population) < self.entropy_threshold
                and len(evaluator.cache) < budget
            ):
                diagnostics["restart_count"] += 1
                population = self._random_population(
                    generator, len(population), feature_count
                )
                if anova_seed is not None:
                    population[0] = anova_seed
                if sfs_seed is not None and len(population) > 1:
                    population[1] = sfs_seed
                best = min(
                    evaluator.cache,
                    key=lambda subset: (-evaluator.cache[subset], subset),
                )
                if len(population) > 2:
                    population[2] = np.isin(np.arange(feature_count), best)
                refreshed = []
                for mask in population:
                    if len(evaluator.cache) >= budget:
                        break
                    refreshed.append(self._evaluate_mask(evaluator, mask, generator))
                population = np.asarray([mask for mask, _ in refreshed], dtype=bool)
                scores = [score for _, score in refreshed]
            if len(evaluator.cache) == evaluations_before_generation:
                subset = _unseen_subset(
                    evaluator.cache,
                    feature_count,
                    lambda: self._random_subset(generator, feature_count),
                )
                if subset is None:
                    stop_reason = "search_space_exhausted"
                    break
                evaluator.evaluate(subset)
                diagnostics["stagnation_evaluations"] += 1
        diagnostics["entropy_mean_before_generation"] = (
            diagnostics["entropy_sum"] / diagnostics["generation_count"]
            if diagnostics["generation_count"]
            else float("nan")
        )
        diagnostics["tournament_size_mean"] = (
            float(np.mean(self._tournament_sizes))
            if self._tournament_sizes
            else float("nan")
        )
        diagnostics["tournament_size_min"] = (
            int(min(self._tournament_sizes)) if self._tournament_sizes else None
        )
        diagnostics["tournament_size_max"] = (
            int(max(self._tournament_sizes)) if self._tournament_sizes else None
        )
        return SearchResult(
            evaluator.candidates(self.name),
            len(evaluator.cache),
            evaluator.cache_hits,
            stop_reason,
            tuple(evaluator.checkpoints),
            diagnostics,
        )


class TideGammaZeroSelector(TideSelector):
    """TiDE with gamma fixed to zero for a controlled pressure ablation."""

    name = "tide_gamma0"

    def __init__(self, population_size=100, entropy_threshold=0.05, **kwargs):
        super().__init__(
            population_size=population_size,
            gamma=0.0,
            entropy_threshold=entropy_threshold,
            **kwargs,
        )
        self.configuration = dict(self.configuration)
        self.configuration["method"] = self.name
        self.configuration["tournament_pressure"] = (
            "gamma=0; sample proportion=(1-mean_bit_entropy); target_excluded"
        )


class TideGammaZeroNoAnchorsSelector(TideGammaZeroSelector):
    name = "tide_gamma0_no_anchors"

    def __init__(self, population_size=100, entropy_threshold=0.05):
        super().__init__(
            population_size,
            entropy_threshold,
            use_filter_init=False,
            random_seed_name="tide_gamma0",
        )


class TideGammaZeroNoEntropyRestartSelector(TideGammaZeroSelector):
    name = "tide_gamma0_no_entropy_restart"

    def __init__(self, population_size=100, entropy_threshold=0.05):
        super().__init__(
            population_size,
            entropy_threshold,
            entropy_restart=False,
            random_seed_name="tide_gamma0",
        )


class TideGammaZeroUniformCrossoverSelector(TideGammaZeroSelector):
    """TiDE gamma=0 with a fixed independent 50/50 per-bit crossover."""

    name = "tide_gamma0_uniform_crossover"

    def __init__(self, population_size=100, entropy_threshold=0.05):
        super().__init__(
            population_size,
            entropy_threshold,
            crossover_mode="fixed",
            fixed_crossover_rate=0.5,
            random_seed_name="tide_gamma0",
        )
        self.configuration = dict(self.configuration)
        self.configuration["method"] = self.name
        self.configuration["crossover"] = (
            "uniform_per_bit_CR_0.5_with_forced_mutant_coordinate"
        )
        self.configuration["ablation"] = (
            "replace adaptive_beta_crossover only; retain anchors, entropy-adaptive "
            "tournament guide, entropy restart, and TiDE mutation"
        )


class TideGammaZeroAnovaOnlySelector(TideGammaZeroSelector):
    name = "tide_gamma0_anova_only"

    def __init__(self, population_size=100, entropy_threshold=0.05):
        super().__init__(
            population_size,
            entropy_threshold,
            use_anova_seed=True,
            use_sfs_seed=False,
            random_seed_name="tide_gamma0",
        )


class TideGammaZeroXORSelector(TideGammaZeroSelector):
    name = "tide_gamma0_xor"

    def __init__(self, population_size=100, entropy_threshold=0.05):
        super().__init__(
            population_size,
            entropy_threshold,
            mutation_mode="xor",
            random_seed_name="tide_gamma0",
        )


class TideGammaZeroFixedTournament20Selector(TideGammaZeroSelector):
    name = "tide_gamma0_fixed_tournament20"

    def __init__(self, population_size=100, entropy_threshold=0.05):
        super().__init__(
            population_size,
            entropy_threshold,
            fixed_tournament_size=20,
            random_seed_name="tide_gamma0",
        )
