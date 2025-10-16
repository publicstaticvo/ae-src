import copy
import time
import scipy
import pickle
import tokenize
import dataclasses
import numpy as np
import multiprocessing

from typing import Any
from multiprocessing import Lock
from collections.abc import Collection, Mapping, Iterator, MutableSet, Sequence

from config import Config, ProgramsDatabaseConfig
from code_manipulation import Program, Function

Signature = tuple[float, ...]
ScoresPerTest = Mapping[Any, float]

def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Returns the tempered softmax of 1D finite `logits`."""
    if not np.all(np.isfinite(logits)):
        non_finites = set(logits[~np.isfinite(logits)])
        raise ValueError(f'`logits` contains non-finite value(s): {non_finites}')
    if not np.issubdtype(logits.dtype, np.floating):
        logits = np.array(logits, dtype=np.float32)

    result = scipy.special.softmax(logits / temperature, axis=-1)
    # Ensure that probabilities sum to 1 to prevent error in `np.random.choice`.
    index = np.argmax(result)
    result[index] = 1 - np.sum(result[0:index]) - np.sum(result[index+1:])
    return result


def _reduce_score(scores_per_test: ScoresPerTest, key: str = 'F1') -> float:
    """Reduces per-test scores into a single score."""
    if key in scores_per_test: return float(f"{scores_per_test[key]:.2f}")
    p = scores_per_test['Precision']
    r = scores_per_test['Recall']
    if p == 0 and r == 0: return 0.
    kp, kr = key.split("P")
    kp = int(kp)
    kr = int(kr[:-1])
    return float(f"{(kp + kr) * p * r / (kp * p + kr * r):.2f}")


def _get_signature(scores_per_test: ScoresPerTest) -> Signature:
    """Represents test scores as a canonical signature."""
    return tuple(scores_per_test[k] for k in sorted(scores_per_test.keys()))
                

class GlobalState:
    def __init__(self):
        self.manager = multiprocessing.Manager()
        self.lock = self.manager.Lock()
        # 存储各manager的最佳程序 {metric: (score, program, scores_per_test)}
        self.best_programs = self.manager.dict()  
        self.last_update_time = self.manager.dict()


class ProgramsDatabase:
    def __init__(self, config, template, function_to_evolve):
        self._global_state = GlobalState()
        self._config = config
        self._template = template
        self._function_to_evolve = function_to_evolve
        self._island_managers = {}
        
        # Create island managers for each priority metric
        for metric in config.num_islands_per_metric:
            self._island_managers[metric] = IslandManager(config, template, function_to_evolve, metric, self._global_state)
                
        # Assign islands to managers
        self._island_to_manager = []
        for island_id, metric in enumerate(config.num_islands_per_metric):
            manager = self._island_managers[metric]
            for _ in range(config.num_islands_per_metric[metric]):
                self._island_to_manager.append((manager, manager.add_island()))
        self._request_queues = {metric: self._global_state.manager.Queue() for metric in self._island_managers}
        self._response_queues = {metric: self._global_state.manager.Queue() for metric in self._island_managers}

    # 不需要get_prompt()，每个进程上的IslandManager会自己get_prompt，处理一下island_id和local_island_id的问题
    def register_program(self, program, island_id, scores_per_test):
        if island_id is None:
            for manager in self._island_managers.values():
                manager.register_program(program, island_id, scores_per_test, False)
        else:
            manager, local_island_id = self._island_to_manager[island_id]
            manager.register_program(program, local_island_id, scores_per_test, False)
                
                
class IslandManager:
    """Manager for islands with the same priority metric."""
    
    def __init__(self, config, template, function_to_evolve, priority_key, global_state):
        self._config = config
        self._template = template
        self._function_to_evolve = function_to_evolve
        self._priority_key = priority_key
        self._islands = []
        self._best_score_per_island = []
        self._best_program_per_island = []
        self._best_scores_per_test_per_island = []
        self._global_state = global_state
        self._last_reset_time = time.time()

        with self._global_state.lock:
            self._global_state.best_programs[priority_key] = (-float('inf'), None, None)
            self._global_state.last_update_time[priority_key] = self._last_reset_time

    def get_stat(self) -> str:
        stat = f"Manager for {self._priority_key} Per island:\n"
        for i, island in enumerate(self._islands):
            stat += f"\tIsland {i}:\n"
            stat += f"\t\tNumber of Programs: {sum([len(v._lengths) for v in island._clusters.values()])}\n"
            stat += f"\t\tBest score: {self._best_score_per_island[i]}\n"
            stat += f"\t\tBest score_per_test: {self._best_scores_per_test_per_island[i]}\n"
            stat += f"\t\tBest program:\n{self._best_program_per_island[i]}\n"
        return stat
        
    def add_island(self):
        island_id = len(self._islands)
        self._islands.append(Island(
            self._template,
            self._function_to_evolve,
            self._config.cluster_sampling_temperature_init,
            self._config.cluster_sampling_temperature_period,
            self._priority_key
        ))
        self._best_score_per_island.append(-float('inf'))
        self._best_program_per_island.append(None)
        self._best_scores_per_test_per_island.append(None)
        return island_id
    
    def _register_program_in_island(self, program, island_id, scores_per_test):   
        self._islands[island_id].register_program(program, scores_per_test)
        score = _reduce_score(scores_per_test, self._priority_key)
        if score > self._best_score_per_island[island_id]:
            self._best_score_per_island[island_id] = score
            self._best_program_per_island[island_id] = program
            self._best_scores_per_test_per_island[island_id] = scores_per_test
        if score > self._global_state.best_programs.get(self._priority_key, (-float('inf'), None, None))[0]:
            self._global_state.best_programs[self._priority_key] = (score, program, scores_per_test)
        assert self._global_state.best_programs[self._priority_key][0] == max(self._best_score_per_island), \
               (self._priority_key, self._global_state.best_programs[self._priority_key], self._best_score_per_island)
        
    def register_program(self, program, island_id, scores_per_test, is_main_process):
        if island_id is None:
            # This is a program added at the beginning, so adding it to all islands.
            for island_id in range(len(self._islands)):
                self._register_program_in_island(program, island_id, scores_per_test)
        else:
            self._register_program_in_island(program, island_id, scores_per_test)

        if is_main_process: self._check_and_reset()
            
    def get_prompt(self):
        island_id = np.random.randint(len(self._islands))
        code, scores_per_tests = self._islands[island_id].get_prompt()
        return code, island_id, scores_per_tests

    def _check_and_reset(self):
        """检查是否需要进行岛屿重置"""
        current_time = time.time()
        if current_time - self._last_reset_time < self._config.reset_period:
            return

        # 找到所有metric中的最高分
        best_score = -float('inf')
        founder = None
        founder_scores = None
        best_programs_copy = dict(self._global_state.best_programs.items())
        for score, program, scores_per_test in best_programs_copy.values():
            # score, program, scores_per_test = self._global_state.best_programs[metric]
            new_reduced_score = _reduce_score(scores_per_test, self._priority_key)
            if new_reduced_score > best_score:
                best_score = new_reduced_score
                founder = program
                founder_scores = scores_per_test

        if founder is not None:
            # 执行本地重置逻辑
            self._reset_islands(founder, founder_scores)
            self._last_reset_time = current_time
        
    def _reset_islands(self, founder, founder_scores):
        if founder is None: return
        metrics = [(i, self._best_score_per_island[i]) for i in range(len(self._islands))]
        indices_sorted_by_score = sorted(metrics, key=lambda x: x[1])
        num_islands_to_reset = len(indices_sorted_by_score) // 2
        for i in range(num_islands_to_reset):
            island_id = indices_sorted_by_score[i][0]
            self._islands[island_id] = Island(
                self._template,
                self._function_to_evolve,
                self._config.cluster_sampling_temperature_init,
                self._config.cluster_sampling_temperature_period,
                self._priority_key
            )
            self._best_score_per_island[island_id] = -float('inf')
            self.register_program(founder, island_id, founder_scores, False)


class Island:
    """A sub-population of the programs database."""

    def __init__(
            self,
            template: Program,
            function_to_evolve: str,
            cluster_sampling_temperature_init: float,
            cluster_sampling_temperature_period: int,
            priority_key: str,
    ) -> None:
        self._template: Program = template
        self._function_to_evolve: str = function_to_evolve
        self._cluster_sampling_temperature_init = cluster_sampling_temperature_init
        self._cluster_sampling_temperature_period = (cluster_sampling_temperature_period)
        self._clusters = {}
        self._priority_key = priority_key
        self._num_programs: int = 0

    def register_program(self, program: Function, scores_per_test: ScoresPerTest) -> None:
        """Stores a program on this island, in its appropriate cluster."""
        signature = _get_signature(scores_per_test)
        if signature not in self._clusters:
            score = _reduce_score(scores_per_test, self._priority_key)
            self._clusters[signature] = Cluster(score, program, scores_per_test)
        else:
            self._clusters[signature].register_program(program, scores_per_test)
        self._num_programs += 1

    def get_prompt(self) -> tuple[str, int]:
        """Constructs a prompt containing functions from this island."""
        signatures = list(self._clusters.keys())
        cluster_scores = np.array([self._clusters[signature].score for signature in signatures])

        # Convert scores to probabilities using softmax with temperature schedule.
        period = self._cluster_sampling_temperature_period
        temperature = self._cluster_sampling_temperature_init * (1 - (self._num_programs % period) / period)
        probabilities = _softmax(cluster_scores, temperature)
        idx = np.random.choice(len(signatures), p=probabilities)
        chosen_signature = signatures[idx]
        chosen_cluster = self._clusters[chosen_signature]
        chosen_implementation, chosen_scores_per_test = chosen_cluster.sample_program()
        return str(chosen_implementation), chosen_scores_per_test


class Cluster:
    """A cluster of programs on the same island and with the same Signature."""

    def __init__(self, score: float, implementation: Function, scores_per_test: ScoresPerTest):
        self._score = score
        self._programs: list[Function] = [implementation]
        self._lengths: list[int] = [len(str(implementation))]
        self._scores_per_tests: list[ScoresPerTest] = [scores_per_test]

    @property
    def score(self) -> float:
        """Reduced score of the signature that this cluster represents."""
        return self._score

    def register_program(self, program: Function, scores_per_test: ScoresPerTest) -> None:
        """Adds `program` to the cluster."""
        self._programs.append(program)
        self._lengths.append(len(str(program)))
        self._scores_per_tests.append(scores_per_test)

    def sample_program(self) -> tuple[Function, ScoresPerTest]:
        """Samples a program, giving higher probability to shorther programs."""
        normalized_lengths = (np.array(self._lengths) - min(self._lengths)) / (max(self._lengths) + 1e-6)
        probabilities = _softmax(-normalized_lengths, temperature=1.0)
        idx = np.random.choice(list(range(len(self._programs))), p=probabilities)
        return self._programs[idx], self._scores_per_tests[idx]