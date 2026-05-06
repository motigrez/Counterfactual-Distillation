# Copyright 2025 Bytedance Ltd. and/or its affiliates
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
"""
Tests for the analytical Pass@k advantage in verl.trainer.ppo.core_algos.
"""

import unittest

import numpy as np
import torch

from verl.trainer.ppo.core_algos import compute_passk_analytic_outcome_advantage


class TestPassKAnalyticOutcomeAdvantage(unittest.TestCase):
    def test_matches_closed_form_with_unique_trajectory_counting(self):
        token_level_rewards = torch.zeros((8, 2), dtype=torch.float32)
        response_mask = torch.ones_like(token_level_rewards)

        # Four unique trajectories, each duplicated across two step-level rows.
        index = np.array(["prompt-0"] * 8, dtype=object)
        traj_index = np.array(
            ["traj-0", "traj-0", "traj-1", "traj-1", "traj-2", "traj-2", "traj-3", "traj-3"],
            dtype=object,
        )
        outcome_labels = np.array([1, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)

        advantages, returns = compute_passk_analytic_outcome_advantage(
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=index,
            traj_index=traj_index,
            k=2,
            outcome_labels=outcome_labels,
        )

        expected_seq_advantages = torch.tensor(
            [1.0, 1.0, -1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0],
            dtype=torch.float32,
        )
        expected = expected_seq_advantages.unsqueeze(-1).expand(-1, 2)

        self.assertTrue(torch.allclose(advantages, expected, atol=1e-6))
        self.assertTrue(torch.equal(advantages, returns))

    def test_degenerate_all_positive_group_returns_zero(self):
        token_level_rewards = torch.zeros((4, 3), dtype=torch.float32)
        response_mask = torch.ones_like(token_level_rewards)

        index = np.array(["prompt-0"] * 4, dtype=object)
        traj_index = np.array(["traj-0", "traj-1", "traj-2", "traj-3"], dtype=object)
        outcome_labels = np.ones(4, dtype=np.float32)

        advantages, returns = compute_passk_analytic_outcome_advantage(
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=index,
            traj_index=traj_index,
            k=2,
            outcome_labels=outcome_labels,
        )

        self.assertTrue(torch.equal(advantages, torch.zeros_like(advantages)))
        self.assertTrue(torch.equal(advantages, returns))


if __name__ == "__main__":
    unittest.main()
