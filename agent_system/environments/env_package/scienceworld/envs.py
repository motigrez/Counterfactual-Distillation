# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from copy import deepcopy
import json
from typing import Any, Dict, Iterable, List, Optional
import os
import sys

import gymnasium as gym
import numpy as np
import ray


def _iter_scienceworld_import_paths(source_path: Optional[str]) -> Iterable[str]:
    raw_candidates = [
        source_path,
        os.environ.get("SCIENCEWORLD_SRC"),
    ]
    for raw_path in raw_candidates:
        if not raw_path:
            continue
        abs_path = os.path.abspath(os.path.expanduser(raw_path))
        yield abs_path
        yield os.path.join(abs_path, "build", "lib")


def _load_scienceworld_env_cls(source_path: Optional[str]):
    try:
        from scienceworld import ScienceWorldEnv

        return ScienceWorldEnv
    except ImportError as original_exc:
        for candidate in _iter_scienceworld_import_paths(source_path):
            if not os.path.isdir(candidate):
                continue
            if candidate not in sys.path:
                sys.path.insert(0, candidate)
            try:
                from scienceworld import ScienceWorldEnv

                return ScienceWorldEnv
            except ImportError:
                continue

    raise ImportError(
        "ScienceWorld is not installed. Install `scienceworld`, or set "
        "`env.scienceworld.source_path` / `SCIENCEWORLD_SRC` to a local ScienceWorld checkout."
    ) from original_exc


def _normalize_reset_kwargs(kwargs: Any) -> List[Dict[str, Any]]:
    if kwargs is None:
        raise ValueError(
            "ScienceWorld requires per-sample `env_kwargs` with at least `task_name` and `variation`."
        )
    if isinstance(kwargs, dict):
        return [kwargs]
    return list(kwargs)


def _coerce_episode_kwargs(reset_kwargs: Dict[str, Any], default_simplification_str: str) -> Dict[str, Any]:
    task_name = reset_kwargs.get("task_name")
    variation = reset_kwargs.get("variation", reset_kwargs.get("var_num"))
    if task_name is None or variation is None:
        raise ValueError(
            "Each ScienceWorld env_kwargs item must include `task_name` and `variation` (or `var_num`)."
        )

    simplification_str = reset_kwargs.get("simplification_str", default_simplification_str)
    return {
        "task_id": reset_kwargs.get("task_id", reset_kwargs.get("task_key", task_name)),
        "task_name": task_name,
        "variation": int(variation),
        "simplification_str": simplification_str,
        "data_source": reset_kwargs.get("data_source", "scienceworld"),
        "split": reset_kwargs.get("split"),
    }


def _load_episode_pool(
    dataset_path: Optional[str],
    split_name: str,
    default_simplification_str: str,
) -> List[Dict[str, Any]]:
    if not dataset_path:
        return []

    resolved_dataset_path = os.path.abspath(os.path.expanduser(dataset_path))
    with open(resolved_dataset_path, encoding="utf-8") as f:
        dataset = json.load(f)

    records = dataset.get(split_name, [])
    if not records:
        raise ValueError(
            f"ScienceWorld dataset `{resolved_dataset_path}` does not contain split `{split_name}`."
        )

    episode_pool = []
    for record in records:
        episode_pool.append(
            _coerce_episode_kwargs(
                {
                    "task_id": record.get("task_id"),
                    "task_name": record.get("task_name"),
                    "variation": record.get("variation", record.get("var_num")),
                    "simplification_str": record.get("simplification_str", default_simplification_str),
                    "data_source": record.get("data_source", f"scienceworld_{split_name}"),
                    "split": record.get("split", split_name),
                },
                default_simplification_str=default_simplification_str,
            )
        )

    return episode_pool


class ScienceWorldWorker:
    """Ray worker that owns one ScienceWorld environment and its JVM."""

    def __init__(
        self,
        source_path: Optional[str],
        jar_path: Optional[str],
        max_steps: int,
        default_simplification_str: str,
    ):
        scienceworld_env_cls = _load_scienceworld_env_cls(source_path)
        resolved_jar_path = None
        if jar_path:
            resolved_jar_path = os.path.abspath(os.path.expanduser(jar_path))

        self.env = scienceworld_env_cls("", serverPath=resolved_jar_path, envStepLimit=max_steps)
        self.default_simplification_str = default_simplification_str
        self.current_episode_metadata: Dict[str, Any] = {}

    def _safe_get_possible_actions(self) -> List[str]:
        try:
            return list(self.env.get_possible_actions())
        except Exception:
            return []

    def _safe_get_possible_objects(self) -> List[str]:
        try:
            return list(self.env.get_possible_objects())
        except Exception:
            return []

    def _augment_info(self, info: Dict[str, Any], done: bool) -> Dict[str, Any]:
        score = float(info.get("score", 0.0))
        info = dict(info)
        info.update(self.current_episode_metadata)
        info["task_description"] = self.env.get_task_description()
        info["action_templates"] = self._safe_get_possible_actions()
        info["possible_objects"] = self._safe_get_possible_objects()
        info["done"] = bool(done)
        info["won"] = bool(done and score >= 100.0)
        info["failed"] = bool(done and score < 100.0)
        return info

    def reset(self, reset_kwargs: Dict[str, Any]):
        episode_kwargs = _coerce_episode_kwargs(reset_kwargs, self.default_simplification_str)
        self.current_episode_metadata = episode_kwargs
        self.env.load(
            episode_kwargs["task_name"],
            episode_kwargs["variation"],
            simplificationStr=episode_kwargs["simplification_str"],
            generateGoldPath=False,
        )

        obs, info = self.env.reset()
        info = self._augment_info(info, done=False)
        return obs, info

    def step(self, action: str):
        obs, reward, done, info = self.env.step(action)
        info = self._augment_info(info, done=done)
        return obs, reward, done, info

    def close(self):
        self.env.close()


class ScienceWorldEnvs(gym.Env):
    def __init__(
        self,
        seed: int,
        env_num: int,
        group_n: int,
        resources_per_worker: Dict[str, Any],
        is_train: bool = True,
        env_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()

        if not ray.is_initialized():
            ray.init()

        env_kwargs = env_kwargs or {}
        self._rng = np.random.RandomState(seed)
        self.env_num = env_num
        self.group_n = group_n
        self.is_train = is_train
        self.num_processes = env_num * group_n
        self.active_envs = self.num_processes
        self.default_simplification_str = env_kwargs.get("simplification_str", "")

        dataset_path = env_kwargs.get("dataset_path")
        split_name = env_kwargs.get("train_split", "train") if is_train else env_kwargs.get("val_split", "test")
        self.episode_pool = _load_episode_pool(
            dataset_path=dataset_path,
            split_name=split_name,
            default_simplification_str=self.default_simplification_str,
        )
        if self.episode_pool:
            print(
                f"[ScienceWorldEnvs] Loaded {len(self.episode_pool)} episodes from split "
                f"`{split_name}` in {os.path.abspath(os.path.expanduser(dataset_path))}"
            )

        worker_cls = ray.remote(**resources_per_worker)(ScienceWorldWorker)
        self.workers = [
            worker_cls.remote(
                env_kwargs.get("source_path"),
                env_kwargs.get("jar_path"),
                env_kwargs.get("max_steps", 50),
                env_kwargs.get("simplification_str", ""),
            )
            for _ in range(self.num_processes)
        ]

    def _sample_reset_kwargs(self) -> List[Dict[str, Any]]:
        if not self.episode_pool:
            raise ValueError(
                "ScienceWorld reset received no explicit `env_kwargs`, and no dataset-backed episode pool "
                "was configured. Set `env.scienceworld.dataset_path`, or provide per-sample `env_kwargs`."
            )

        replace = self.env_num > len(self.episode_pool)
        sampled_indices = self._rng.choice(len(self.episode_pool), size=self.env_num, replace=replace)
        base_samples = [deepcopy(self.episode_pool[idx]) for idx in sampled_indices]

        reset_kwargs = []
        for sample in base_samples:
            for _ in range(self.group_n):
                reset_kwargs.append(deepcopy(sample))
        return reset_kwargs

    def reset(self, kwargs=None):
        if kwargs is None:
            reset_kwargs = self._sample_reset_kwargs()
        else:
            reset_kwargs = _normalize_reset_kwargs(kwargs)

        if len(reset_kwargs) > self.num_processes:
            raise ValueError(
                f"Got {len(reset_kwargs)} ScienceWorld episodes, but only {self.num_processes} workers were created."
            )

        self.active_envs = len(reset_kwargs)
        if self.active_envs == 0:
            return [], []
        futures = [
            worker.reset.remote(reset_kwargs[i])
            for i, worker in enumerate(self.workers[: self.active_envs])
        ]
        results = ray.get(futures)
        obs_list, info_list = map(list, zip(*results))
        return obs_list, info_list

    def step(self, actions: List[str]):
        if len(actions) > self.active_envs:
            raise ValueError(
                f"Got {len(actions)} actions, but only {self.active_envs} ScienceWorld environments are active."
            )

        if not actions:
            return [], [], [], []
        futures = [
            worker.step.remote(actions[i])
            for i, worker in enumerate(self.workers[: len(actions)])
        ]
        results = ray.get(futures)
        obs_list, reward_list, done_list, info_list = map(list, zip(*results))
        return obs_list, reward_list, done_list, info_list

    def close(self):
        for worker in self.workers:
            try:
                ray.get(worker.close.remote())
            except Exception:
                pass
            ray.kill(worker)


def build_scienceworld_envs(
    seed: int,
    env_num: int,
    group_n: int,
    resources_per_worker: Dict[str, Any],
    is_train: bool = True,
    env_kwargs: Optional[Dict[str, Any]] = None,
):
    return ScienceWorldEnvs(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        resources_per_worker=resources_per_worker,
        is_train=is_train,
        env_kwargs=env_kwargs,
    )
