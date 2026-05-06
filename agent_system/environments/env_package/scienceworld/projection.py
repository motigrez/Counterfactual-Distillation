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

from typing import List, Tuple
import re


_ACTION_RE = re.compile(
    r"[<\[(]"
    r"\s*action\s*"
    r"[>\])]"
    r"\s*(.*?)\s*"
    r"[<\[(]"
    r"\s*/\s*action\s*"
    r"[>\])]",
    re.IGNORECASE | re.DOTALL,
)


def scienceworld_projection(actions: List[str]) -> Tuple[List[str], List[int]]:
    projected_actions: List[str] = []
    valids = [0] * len(actions)

    for i, original_action in enumerate(actions):
        extracted_action = ""
        match = _ACTION_RE.search(original_action)
        if match:
            extracted_action = re.sub(r"\s+", " ", match.group(1)).strip().lower()

        if extracted_action:
            projected_actions.append(extracted_action)
            valids[i] = 1
        else:
            projected_actions.append("look around")

        lowered_action = original_action.lower()
        if "<think>" not in lowered_action or "</think>" not in lowered_action:
            valids[i] = 0

        if re.search(r"[\u4e00-\u9fff]", original_action):
            valids[i] = 0

    return projected_actions, valids
