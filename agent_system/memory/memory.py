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

from typing import List, Dict, Any, Tuple
import numpy as np
from .base import BaseMemory


def _truncate_observation(obs: Any, max_chars: int | None) -> str:
    obs_text = str(obs)
    if max_chars is None or max_chars <= 0 or len(obs_text) <= max_chars:
        return obs_text
    return obs_text[:max_chars] + "..."


def _select_history_indices(
    rng: np.random.Generator,
    total_steps: int,
    history_length: int,
    strategy: str,
    recency_power: float,
    always_include_last: bool,
) -> List[int]:
    if history_length <= 0 or total_steps <= 0:
        return []

    if strategy == "recent":
        start_idx = max(0, total_steps - history_length)
        return list(range(start_idx, total_steps))

    if strategy != "long_tail":
        raise ValueError(f"Unsupported memory strategy: {strategy}")

    if total_steps <= history_length:
        return list(range(total_steps))

    candidate_indices = np.arange(total_steps)
    selected_indices: List[int] = []
    sample_size = history_length

    if always_include_last:
        selected_indices.append(total_steps - 1)
        candidate_indices = candidate_indices[:-1]
        sample_size -= 1

    if sample_size <= 0 or len(candidate_indices) == 0:
        return sorted(selected_indices)

    ages = total_steps - candidate_indices
    weights = 1.0 / np.power(ages.astype(np.float64), max(recency_power, 1e-6))
    weights = weights / weights.sum()
    sampled_indices = rng.choice(
        candidate_indices,
        size=min(sample_size, len(candidate_indices)),
        replace=False,
        p=weights,
    )
    selected_indices.extend(sampled_indices.tolist())
    return sorted(selected_indices)

class SimpleMemory(BaseMemory):
    """
    Memory manager: responsible for storing & fetching per‑environment history records.
    """
    def __init__(self, seed: int | None = None):
        self._data = None
        self.keys = None
        self.batch_size = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        return self._data[idx]

    def reset(self, batch_size: int):
        if self._data is not None:
            self._data.clear()
        self._data = [[] for _ in range(batch_size)]
        self.batch_size = batch_size
        self.keys = None

    def store(self, record: Dict[str, List[Any]]):
        """
        Store a new record (one step of history) for each environment instance.

        Args:
            record (Dict[str, List[Any]]):
                A dictionary where each key corresponds to a type of data 
                (e.g., 'text_obs', 'action'), and each value is a list of 
                length `batch_size`, containing the data for each environment.
        """
        if self.keys is None:
            self.keys = list(record.keys())
        assert self.keys == list(record.keys())

        for env_idx in range(self.batch_size):
            self._data[env_idx].append({k: record[k][env_idx] for k in self.keys})

    def fetch(
        self,
        history_length: int,
        obs_key: str = "text_obs",
        action_key: str = "action",
        strategy: str = "recent",
        observation_max_chars: int | None = None,
        recency_power: float = 1.5,
        always_include_last: bool = True,
    ) -> Tuple[List[str], List[int]]:
        """
        Fetch and format recent interaction history for each environment instance.
        Args:
            history_length (int):
                Maximum number of past steps to retrieve per environment.
            obs_key (str, default="text_obs"):
                The key name used to access the observation in stored records.
                For example: "text_obs" or "Observation", depending on the environment.
            action_key (str, default="action"):
                The key name used to access the action in stored records.
                For example: "action" or "Action".
        Returns:
            memory_contexts : List[str]
                A list of formatted action history strings for each environment.
            valid_lengths : List[int]
                A list of the actual number of valid history steps per environment.
        """
        memory_contexts, valid_lengths = [], []

        for env_idx in range(self.batch_size):
            selected_indices = _select_history_indices(
                rng=self._rng,
                total_steps=len(self._data[env_idx]),
                history_length=history_length,
                strategy=strategy,
                recency_power=recency_power,
                always_include_last=always_include_last,
            )
            selected_records = [self._data[env_idx][step_idx] for step_idx in selected_indices]
            valid_len = len(selected_records)

            lines = []
            for step_idx, rec in zip(selected_indices, selected_records):
                step_num = step_idx + 1
                act = rec[action_key]
                obs = _truncate_observation(rec[obs_key], observation_max_chars)
                lines.append(
                    f"[Observation {step_num}: '{obs}', Action {step_num}: '{act}']"
                )

            memory_contexts.append("\n".join(lines))
            valid_lengths.append(valid_len)

        return memory_contexts, valid_lengths
    

class SearchMemory(BaseMemory):
    """
    Memory manager for search tasks: responsible for storing & fetching
    """
    def __init__(self, seed: int | None = None):
        self._data = None
        self.keys = None
        self.batch_size = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        return self._data[idx]

    def reset(self, batch_size: int):
        if self._data is not None:
            self._data.clear()
        self._data = [[] for _ in range(batch_size)]
        self.batch_size = batch_size
        self.keys = None

    def store(self, record: Dict[str, List[Any]]):
        """
        Store a new record (one step of history) for each environment instance.

        Args:
            record (Dict[str, List[Any]]):
                A dictionary where each key corresponds to a type of data 
                (e.g., 'text_obs', 'action'), and each value is a list of 
                length `batch_size`, containing the data for each environment.
        """
        if self.keys is None:
            self.keys = list(record.keys())
        assert self.keys == list(record.keys())

        for env_idx in range(self.batch_size):
            self._data[env_idx].append({k: record[k][env_idx] for k in self.keys})

    def fetch(
        self,
        history_length: int,
        obs_key: str,
        action_key: str,
        strategy: str = "recent",
        observation_max_chars: int | None = None,
        recency_power: float = 1.5,
        always_include_last: bool = True,
    ) -> Tuple[List[str], List[int]]:
        """
        Fetch and format recent interaction history for each environment instance.
        Args:
            history_length (int):
                Maximum number of past steps to retrieve per environment.
            obs_key (str):
                The key name used to access the observation in stored records.
                For example: "text_obs" or "Observation", depending on the environment.
            action_key (str):
                The key name used to access the action in stored records.
                For example: "action" or "Action".
        Returns:
            memory_contexts : List[str]
                A list of formatted action history strings for each environment.
            valid_lengths : List[int]
                A list of the actual number of valid history steps per environment.
        """
        memory_contexts, valid_lengths = [], []

        for env_idx in range(self.batch_size):
            selected_indices = _select_history_indices(
                rng=self._rng,
                total_steps=len(self._data[env_idx]),
                history_length=history_length,
                strategy=strategy,
                recency_power=recency_power,
                always_include_last=always_include_last,
            )
            selected_records = [self._data[env_idx][step_idx] for step_idx in selected_indices]
            valid_len = len(selected_records)

            lines = []
            for step_idx, rec in zip(selected_indices, selected_records):
                step_num = step_idx + 1
                act = rec[action_key]
                obs = _truncate_observation(rec[obs_key], observation_max_chars)
                lines.append(
                    f"Step {step_num}:{act} {obs}\n"
                )

            memory_contexts.append("\n".join(lines))
            valid_lengths.append(valid_len)

        return memory_contexts, valid_lengths
