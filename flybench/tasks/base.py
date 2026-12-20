"""FROZEN task interface and budget-tracked environment for flybench."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from abc import ABC, abstractmethod
from typing import Any


class BaseTask(ABC):
    """Abstract interface for a fast, deterministic CPU optimization task."""

    name: str
    split: str  # "meta_dev" or "meta_holdout"

    @abstractmethod
    def baseline_candidate(self) -> dict[str, Any]:
        """Return the canonical starting candidate."""

    @abstractmethod
    def random_candidate(self, rng: random.Random) -> dict[str, Any]:
        """Sample a valid random candidate."""

    @abstractmethod
    def operators(self) -> list[str]:
        """Return named mutation operators available on this task."""

    @abstractmethod
    def mutate(self, candidate: dict[str, Any], operator: str, rng: random.Random) -> dict[str, Any]:
        """Apply a named mutation operator to produce a new valid candidate."""

    @abstractmethod
    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        """Combine two parent candidates into a valid child candidate."""

    @abstractmethod
    def complexity(self, candidate: dict[str, Any]) -> float:
        """Return non-negative complexity measure (higher = more complex / overfit-prone)."""

    @abstractmethod
    def behavior_descriptor(self, candidate: dict[str, Any]) -> tuple[int, int]:
        """Return a 2D discrete cell descriptor for quality-diversity archives."""

    def candidate_key(self, candidate: dict[str, Any]) -> str:
        """Canonical hash key for tabu deduplication."""
        payload = json.dumps(candidate, sort_keys=True, separators=(",", ":"))
        return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()

    @abstractmethod
    def evaluate_dev(
        self,
        candidate: dict[str, Any],
        fold_idx: int | None = None,
        num_folds: int = 3,
    ) -> float:
        """Score candidate on the dev split (or a single dev fold). Higher is better."""

    @abstractmethod
    def evaluate_test(self, candidate: dict[str, Any]) -> float:
        """Score candidate on the strictly unseen test split. Higher is better."""


class TaskEnv:
    """Budget-enforced public environment passed into search_strategy.run_search."""

    def __init__(self, task: BaseTask, seed: int, budget_evals: float = 60.0) -> None:
        self._task = task
        self.task_name = task.name
        self.seed = int(seed)
        self.budget_evals = float(budget_evals)
        self.budget_used = 0.0
        self.n_dev_calls = 0
        self.n_fold_calls = 0
        self.explored_behaviors: set[tuple[int, int]] = set()
        self._cache: dict[tuple[str, int | None, int], float] = {}
        self._history: list[dict[str, Any]] = []

    @property
    def budget_remaining(self) -> float:
        return max(0.0, self.budget_evals - self.budget_used)

    @property
    def operator_names(self) -> list[str]:
        return list(self._task.operators())

    def baseline_candidate(self) -> dict[str, Any]:
        return copy.deepcopy(self._task.baseline_candidate())

    def random_candidate(self, rng: random.Random) -> dict[str, Any]:
        return copy.deepcopy(self._task.random_candidate(rng))

    def mutate(self, candidate: dict[str, Any], operator: str, rng: random.Random) -> dict[str, Any]:
        return copy.deepcopy(self._task.mutate(copy.deepcopy(candidate), operator, rng))

    def crossover(self, a: dict[str, Any], b: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        return copy.deepcopy(self._task.crossover(copy.deepcopy(a), copy.deepcopy(b), rng))

    def candidate_key(self, candidate: dict[str, Any]) -> str:
        return self._task.candidate_key(candidate)

    def complexity(self, candidate: dict[str, Any]) -> float:
        return float(self._task.complexity(candidate))

    def behavior_descriptor(self, candidate: dict[str, Any]) -> tuple[int, int]:
        return self._task.behavior_descriptor(candidate)

    def _charge(self, cost: float) -> None:
        if self.budget_used + cost > self.budget_evals + 1e-9:
            raise RuntimeError(
                f"Evaluation budget exceeded on {self.task_name}: "
                f"{self.budget_used + cost:.3f} > {self.budget_evals:.3f}"
            )
        self.budget_used += cost

    def evaluate_dev(self, candidate: dict[str, Any]) -> dict[str, Any]:
        """Evaluate on full dev split (cost = 1.0 budget unit)."""
        self._charge(1.0)
        key = self._task.candidate_key(candidate)
        ck = (key, None, 3)
        if ck in self._cache:
            score = self._cache[ck]
        else:
            score = float(self._task.evaluate_dev(candidate, fold_idx=None, num_folds=3))
            self._cache[ck] = score
        comp = float(self._task.complexity(candidate))
        beh = self._task.behavior_descriptor(candidate)
        self.explored_behaviors.add(beh)
        self.n_dev_calls += 1
        out = {"score": score, "complexity": comp, "behavior": beh, "key": key}
        self._history.append(out)
        return out

    def evaluate_dev_fold(
        self,
        candidate: dict[str, Any],
        fold_idx: int,
        num_folds: int = 3,
    ) -> dict[str, Any]:
        """Evaluate on one deterministic dev fold (cost = 1.0 / num_folds budget units)."""
        if num_folds < 2 or not (0 <= fold_idx < num_folds):
            raise ValueError(f"Invalid fold_idx={fold_idx} for num_folds={num_folds}")
        self._charge(1.0 / num_folds)
        key = self._task.candidate_key(candidate)
        ck = (key, fold_idx, num_folds)
        if ck in self._cache:
            score = self._cache[ck]
        else:
            score = float(self._task.evaluate_dev(candidate, fold_idx=fold_idx, num_folds=num_folds))
            self._cache[ck] = score
        comp = float(self._task.complexity(candidate))
        beh = self._task.behavior_descriptor(candidate)
        self.explored_behaviors.add(beh)
        self.n_fold_calls += 1
        return {"score": score, "complexity": comp, "behavior": beh, "key": key, "fold": fold_idx}

    def _evaluate_test(self, candidate: dict[str, Any]) -> float:
        """Private: called ONLY by frozen meta_eval.py."""
        return float(self._task.evaluate_test(candidate))
