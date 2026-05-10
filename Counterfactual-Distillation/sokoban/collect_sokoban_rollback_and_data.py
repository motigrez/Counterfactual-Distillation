#!/usr/bin/env python3
"""
Merged Sokoban rollback collection + data sampling pipeline.

This script combines the responsibilities of:
  - collect_sokoban_rollback.py
  - collect_sokoban_data.py

Key behavior changes in this merged version:
1. Rollback child branches persist the full pre-rollback prefix steps, so later
   sampling does not need to reconstruct prefix prompts from parent attempts.
2. After a rollback happens, every subsequent action prompt in that branch
   includes the rollback experience.
3. Rollback collection randomly samples 500 examples from the selected split by
   default (train split by default) instead of using the entire split.
4. Reflection data can optionally be emitted into the final dataset by passing
   --sample-reflection to sample/pipeline.
5. Sampling is done at the sample level:
   - discard samples whose groups all fail
   - if any group has first-attempt success, treat the sample as a
     first-attempt-success sample and sample 30% of one successful first-attempt
     trajectory
   - otherwise, randomly select up to 3 successful attempts across all groups,
     remove experience text from their prompts, sample 30% of each trajectory,
     and optionally add the full reflection chain for each selected successful
     branch

Example usage:
  python3 our/sokoban/collect_sokoban_rollback_and_data.py collect \
      --seeds our/sokoban/sokoban_seeds.json \
      --model Qwen/Qwen2.5-7B-Instruct \
      --base-url http://localhost:8000/v1 \
      --output-dir results/sokoban_rollback_train

  python3 our/sokoban/collect_sokoban_rollback_and_data.py sample \
      --data-dir results/sokoban_rollback_train \
      --output results/sokoban_rollback_train/sokoban_train.parquet

  python3 our/sokoban/collect_sokoban_rollback_and_data.py pipeline \
      --seeds our/sokoban/sokoban_seeds.json \
      --model Qwen/Qwen2.5-7B-Instruct \
      --base-url http://localhost:8000/v1 \
      --output-dir results/sokoban_rollback_train \
      --output results/sokoban_rollback_train/sokoban_train.parquet
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import sys
import traceback
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Set, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

ACTION_TEXT_TO_INT = {"up": 1, "down": 2, "left": 3, "right": 4}
ACTION_INT_TO_TEXT = {0: "Still", 1: "Up", 2: "Down", 3: "Left", 4: "Right"}

PERIODIC_REGRET_STEPS = [5, 10]
MAX_STEPS = 15
DEFAULT_HISTORY_LENGTH = 2
DEFAULT_SUBSET_SIZE = 500
DEFAULT_SAMPLE_RATE = 0.3
DEFAULT_SAMPLE_SEED = 42
_SOKOBAN_RUNTIME: Optional[Tuple[Any, str, str]] = None


PERIODIC_ROLLBACK_TEMPLATE = """\
You are an expert agent operating in the Sokoban environment.

# Task
Push all boxes (`X`) onto all target spots (`O`).

You have completed {completed_steps} step(s).

╔════════════════════════════════════════════════════════════════════╗
║                    🤔 TRAJECTORY REVIEW 🤔                          ║
╚════════════════════════════════════════════════════════════════════╝

Below is your full trajectory (Steps 1-{total_steps}):
{trajectory}

Your goal is to assess whether there is an earlier step where:
- the chosen action was not optimal in hindsight, OR
- the trajectory became inefficient or unproductive, OR
- an alternative decision could lead to faster or more reliable progress.

If you identify such a step, you can **go back to that step** and try a different approach.

First analyze inside <think> </think> tags. Consider:
- What you learned about the environment layout
- Key insight that should guide a new attempt
- Which specific step (if any) should be revisited

Then provide your decision:
<step>
The step number to go back to (must be between 1 and {total_steps})
</step>

<experience>
A concise summary (2-3 sentences) of what you learned and what to try differently.
</experience>

Note: Always wrap reasoning in <think> </think> first, then provide <step> and <experience>.
"""

FAILURE_ROLLBACK_TEMPLATE = """\
You are an expert agent operating in the Sokoban environment.

# Task
Push all boxes (`X`) onto all target spots (`O`).

You have taken {total_steps} step(s) but the task failed (steps exhausted without solving the puzzle).

╔════════════════════════════════════════════════════════════════════╗
║                    ⚠️ FAILURE ANALYSIS ⚠️                           ║
╚════════════════════════════════════════════════════════════════════╝

Below is your full trajectory (Steps 1-{total_steps}):
{trajectory}

Analyze your failed attempt and identify where things went wrong.
You have a chance to go back to a specific step and try a different approach.

First analyze inside <think> </think> tags. Consider:
1. Where did the path become unproductive (e.g., box pushed into a dead-end corner)?
2. What key mistake or missing insight did you identify?
3. What approach failed and why?
4. What should guide the new attempt?

Then provide your decision:
<step>
The step number to go back to (must be between 1 and {total_steps})
</step>

<experience>
A concise summary (2-3 sentences) of what you learned and what to try differently.
</experience>

Note: Always wrap reasoning in <think> </think> first, then provide <step> and <experience>.
"""


# -----------------------------------------------------------------------------
# Regexes
# -----------------------------------------------------------------------------

_THINK_RE = re.compile(r"<\s*think\s*>.*?<\s*/\s*think\s*>", re.IGNORECASE | re.DOTALL)
_ACTION_RE = re.compile(r"<\s*action\s*>(.*?)<\s*/\s*action\s*>", re.IGNORECASE | re.DOTALL)
_STEP_RE = re.compile(r"<\s*step\s*>(.*?)<\s*/\s*step\s*>", re.IGNORECASE | re.DOTALL)
_EXPERIENCE_RE = re.compile(r"<\s*experience\s*>(.*?)<\s*/\s*experience\s*>", re.IGNORECASE | re.DOTALL)


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now().isoformat()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def dump_json(path: str, obj: Any) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def maybe_import_openai() -> Any:
    try:
        from openai import OpenAI  # ty: ignore[unresolved-import]
    except ImportError as exc:
        raise ImportError("Please install the openai package first: pip install openai") from exc
    return OpenAI


def get_sokoban_runtime() -> Tuple[Any, str, str]:
    global _SOKOBAN_RUNTIME
    if _SOKOBAN_RUNTIME is None:
        from agent_system.environments.env_package.sokoban.sokoban.env import SokobanEnv
        from agent_system.environments.prompts.sokoban import (
            SOKOBAN_TEMPLATE,
            SOKOBAN_TEMPLATE_NO_HIS,
        )

        _SOKOBAN_RUNTIME = (SokobanEnv, SOKOBAN_TEMPLATE, SOKOBAN_TEMPLATE_NO_HIS)
    return _SOKOBAN_RUNTIME


def remove_experience_from_prompt(prompt: str) -> str:
    pattern = r"\n\n💡 Experience from previous attempt:.*$"
    return re.sub(pattern, "", prompt, flags=re.DOTALL)


def normalize_group_name(group_dir: Path) -> str:
    return group_dir.name


def resolve_samples_dir(data_dir: str) -> Path:
    path = Path(data_dir)
    if (path / "samples").is_dir():
        return path / "samples"
    return path


def sample_steps(
    steps: List[dict],
    sample_rate: float,
    rng: random.Random,
) -> List[dict]:
    if not steps:
        return []
    count = max(1, int(len(steps) * sample_rate))
    return rng.sample(steps, min(count, len(steps)))


def maybe_tqdm(iterable: Iterable[Any], desc: str) -> Iterable[Any]:
    try:
        from tqdm import tqdm  # ty: ignore[unresolved-import]

        return tqdm(iterable, desc=desc)
    except Exception:
        return iterable


# -----------------------------------------------------------------------------
# Parsing / model helpers
# -----------------------------------------------------------------------------

def parse_action(response: str) -> Tuple[int, bool]:
    text = response.lower()
    has_think = bool(_THINK_RE.search(text))
    match = _ACTION_RE.search(text)
    if not match or not has_think:
        return 0, False
    extracted = match.group(1).strip()
    for name, val in ACTION_TEXT_TO_INT.items():
        if name in extracted:
            return val, True
    return 0, False


def parse_rollback_response(text: str) -> Tuple[Optional[int], Optional[str]]:
    if not text:
        return None, None

    cleaned = _THINK_RE.sub("", text).strip()

    rollback_step: Optional[int] = None
    step_match = _STEP_RE.search(cleaned)
    if step_match:
        numeric = re.search(r"\d+", step_match.group(1))
        if numeric:
            rollback_step = int(numeric.group())

    experience: Optional[str] = None
    exp_match = _EXPERIENCE_RE.search(cleaned)
    if exp_match:
        experience = exp_match.group(1).strip()

    return rollback_step, experience


def call_model(
    client: Any,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content or ""
    except Exception:
        return ""


# -----------------------------------------------------------------------------
# Prompt builders
# -----------------------------------------------------------------------------

def build_action_prompt(
    current_obs: str,
    history_obs: List[str],
    history_act: List[str],
    current_step: int,
    history_length: int = DEFAULT_HISTORY_LENGTH,
    experience: Optional[str] = None,
) -> str:
    _, sokoban_template, sokoban_template_no_his = get_sokoban_runtime()

    if current_step == 0 or history_length <= 0 or not history_act:
        prompt = sokoban_template_no_his.format(current_observation=current_obs)
    else:
        valid_len = min(len(history_act), history_length)
        obs_win = history_obs[-valid_len:]
        act_win = history_act[-valid_len:]
        history_str = "".join(
            f"\nStep {idx + 1}:\nObservation:\n{obs}\nAction: {act}"
            for idx, (obs, act) in enumerate(zip(obs_win, act_win))
        )
        prompt = sokoban_template.format(
            step_count=current_step,
            history_length=valid_len,
            action_history=history_str,
            current_step=current_step + 1,
            current_observation=current_obs,
        )

    if experience:
        prompt += f"\n\n💡 Experience from previous attempt: {experience}"

    return prompt


def build_trajectory_str(history_obs: List[str], history_act: List[str]) -> str:
    lines = []
    for idx, (obs, act) in enumerate(zip(history_obs, history_act), start=1):
        lines.append(f"🔷 [STEP {idx}] 🔷\nObservation:\n{obs}\nAction: {act}")
    return "\n\n".join(lines)


def build_periodic_rollback_prompt(history_obs: List[str], history_act: List[str]) -> str:
    total_steps = len(history_act)
    trajectory = build_trajectory_str(history_obs, history_act)
    return PERIODIC_ROLLBACK_TEMPLATE.format(
        completed_steps=total_steps,
        total_steps=total_steps,
        trajectory=trajectory,
    )


def build_failure_rollback_prompt(history_obs: List[str], history_act: List[str]) -> str:
    total_steps = len(history_act)
    trajectory = build_trajectory_str(history_obs, history_act)
    return FAILURE_ROLLBACK_TEMPLATE.format(
        total_steps=total_steps,
        trajectory=trajectory,
    )


# -----------------------------------------------------------------------------
# Collection data structures
# -----------------------------------------------------------------------------

@dataclass
class Branch:
    branch_id: str
    attempt_num: int
    depth: int
    parent_id: Optional[str]

    rollback_step: Optional[int]
    rollback_experience: Optional[str]
    rollback_prompt: Optional[str] = None
    rollback_model_output: Optional[str] = None

    # Reflection fields are kept explicitly so downstream sampling does not need
    # to infer whether rollback_* should also be treated as reflection metadata.
    reflection_step: Optional[int] = None
    reflection_experience: Optional[str] = None
    reflection_prompt: Optional[str] = None
    reflection_model_output: Optional[str] = None

    action_sequence: List[str] = field(default_factory=list)
    detailed_steps: List[Dict[str, Any]] = field(default_factory=list)
    children: List[str] = field(default_factory=list)

    status: str = "pending"
    current_step: int = 0
    total_reward: float = 0.0
    success: bool = False

    start_time: Optional[str] = None
    end_time: Optional[str] = None
    failure_reason: Optional[str] = None
    error: Optional[str] = None


# -----------------------------------------------------------------------------
# Collection helpers
# -----------------------------------------------------------------------------

def copy_prefix_steps(detailed_steps: List[Dict[str, Any]], rollback_step: int) -> List[Dict[str, Any]]:
    prefix_steps: List[Dict[str, Any]] = []
    for step_data in detailed_steps:
        step_num = step_data.get("step")
        if isinstance(step_num, int) and step_num < rollback_step:
            prefix = copy.deepcopy(step_data)
            prefix["inherited_from_parent"] = True
            prefix_steps.append(prefix)
    prefix_steps.sort(key=lambda item: item.get("step", 0))
    return prefix_steps


def create_child_branch(
    parent_branch: Branch,
    rollback_step: int,
    rollback_experience: Optional[str],
    rollback_prompt: str,
    rollback_output: str,
    attempt_counter: Dict[str, int],
) -> Branch:
    attempt_counter["count"] += 1
    child_attempt = attempt_counter["count"]
    child_id = f"{parent_branch.branch_id}.{len(parent_branch.children) + 1}"
    child_action_seq = list(parent_branch.action_sequence[: rollback_step - 1])
    child_prefix_steps = copy_prefix_steps(parent_branch.detailed_steps, rollback_step)

    child = Branch(
        branch_id=child_id,
        attempt_num=child_attempt,
        depth=parent_branch.depth + 1,
        parent_id=parent_branch.branch_id,
        rollback_step=rollback_step,
        rollback_experience=rollback_experience,
        rollback_prompt=rollback_prompt,
        rollback_model_output=rollback_output,
        reflection_step=rollback_step,
        reflection_experience=rollback_experience,
        reflection_prompt=rollback_prompt,
        reflection_model_output=rollback_output,
        action_sequence=child_action_seq,
        detailed_steps=child_prefix_steps,
    )
    parent_branch.children.append(child_id)
    return child


def execute_branch(
    branch: Branch,
    seed: int,
    config: Dict[str, Any],
    attempt_counter: Dict[str, int],
) -> Tuple[Branch, List[Branch]]:
    branch.status = "running"
    branch.start_time = now_iso()

    OpenAI = maybe_import_openai()
    client = OpenAI(api_key=config["api_key"], base_url=config["base_url"])

    new_branches: List[Branch] = []

    dim_room: Tuple[int, int] = tuple(config["dim_room"])  # type: ignore[assignment]
    num_boxes: int = config["num_boxes"]
    search_depth: int = config["search_depth"]
    max_steps: int = config["max_steps"]
    model: str = config["model"]
    temperature: float = config["temperature"]
    max_tokens: int = config["max_tokens"]
    max_depth: int = config["max_depth"]
    history_length: int = config.get("history_length", DEFAULT_HISTORY_LENGTH)

    try:
        SokobanEnv, _, _ = get_sokoban_runtime()
        env = SokobanEnv(
            mode="tiny_rgb_array",
            dim_room=dim_room,
            max_steps=max_steps,
            num_boxes=num_boxes,
            search_depth=search_depth,
        )
        obs_text, _ = env.reset(seed=seed)

        history_obs: List[str] = []
        history_act: List[str] = []
        total_reward = 0.0
        done = False
        info: Dict[str, Any] = {}

        # Replay prefix actions only to restore environment state. The child
        # branch already carries the full prefix step records in detailed_steps.
        for action_text in branch.action_sequence:
            obs_before = obs_text
            action_int = ACTION_TEXT_TO_INT.get(action_text.lower(), 0)

            history_obs.append(obs_before)
            history_act.append(ACTION_INT_TO_TEXT[action_int])

            obs_text, reward, done, info = env.step(action_int)
            total_reward += float(reward)

            if done:
                break

        branch.current_step = len(branch.action_sequence)

        if done:
            branch.success = bool(info.get("won", False))
            branch.total_reward = total_reward
            branch.status = "success" if branch.success else "failed"
            branch.end_time = now_iso()
            return branch, new_branches

        # After rollback, every subsequent step includes the rollback experience.
        branch_experience = branch.rollback_experience if branch.rollback_step is not None else None
        triggered_periodic: Set[int] = set()

        while not done and branch.current_step < max_steps:
            obs_before = obs_text
            step_idx = branch.current_step + 1

            prompt = build_action_prompt(
                current_obs=obs_before,
                history_obs=history_obs,
                history_act=history_act,
                current_step=branch.current_step,
                history_length=history_length,
                experience=branch_experience,
            )

            action_int, action_valid = 0, False
            response_text = ""
            for _ in range(3):
                response_text = call_model(client, model, prompt, temperature, max_tokens)
                action_int, action_valid = parse_action(response_text)
                if action_valid:
                    break

            action_text_out = ACTION_INT_TO_TEXT[action_int]
            history_obs.append(obs_before)
            history_act.append(action_text_out)
            branch.action_sequence.append(action_text_out.lower())

            obs_text, reward, done, info = env.step(action_int)
            total_reward += float(reward)
            branch.current_step += 1

            branch.detailed_steps.append(
                {
                    "step": step_idx,
                    "obs_before": obs_before,
                    "prompt": prompt,
                    "model_output": response_text,
                    "action_text": action_text_out,
                    "action_int": action_int,
                    "action_valid": action_valid,
                    "obs_after": obs_text,
                    "reward": float(reward),
                    "done": bool(done),
                    "info": {
                        key: bool(value) if isinstance(value, bool) else value
                        for key, value in info.items()
                    },
                    "replayed": False,
                    "from_rollback": branch.rollback_step is not None,
                    "rollback_experience": branch.rollback_experience,
                    "experience_in_prompt": bool(branch_experience),
                }
            )

            if done:
                break

            if branch.depth < max_depth and branch.current_step in PERIODIC_REGRET_STEPS:
                if branch.current_step not in triggered_periodic:
                    triggered_periodic.add(branch.current_step)
                    rollback_prompt = build_periodic_rollback_prompt(history_obs, history_act)
                    rollback_output = call_model(
                        client, model, rollback_prompt, temperature, max_tokens
                    )
                    rollback_step, rollback_exp = parse_rollback_response(rollback_output)

                    if rollback_step is not None and 1 <= rollback_step <= branch.current_step:
                        child = create_child_branch(
                            parent_branch=branch,
                            rollback_step=rollback_step,
                            rollback_experience=rollback_exp,
                            rollback_prompt=rollback_prompt,
                            rollback_output=rollback_output,
                            attempt_counter=attempt_counter,
                        )
                        new_branches.append(child)

        branch.success = bool(info.get("won", False))
        branch.total_reward = total_reward
        branch.status = "success" if branch.success else "failed"
        branch.end_time = now_iso()

        if not branch.success and branch.current_step >= max_steps and branch.depth < max_depth:
            rollback_prompt = build_failure_rollback_prompt(history_obs, history_act)
            rollback_output = call_model(
                client, model, rollback_prompt, temperature, max_tokens
            )
            rollback_step, rollback_exp = parse_rollback_response(rollback_output)

            if rollback_step is not None and 1 <= rollback_step <= branch.current_step:
                child = create_child_branch(
                    parent_branch=branch,
                    rollback_step=rollback_step,
                    rollback_experience=rollback_exp,
                    rollback_prompt=rollback_prompt,
                    rollback_output=rollback_output,
                    attempt_counter=attempt_counter,
                )
                new_branches.append(child)

        return branch, new_branches

    except Exception as exc:
        branch.status = "failed"
        branch.failure_reason = "exception"
        branch.error = str(exc)
        branch.end_time = now_iso()
        traceback.print_exc()
        return branch, []


def execute_group_search(
    sample_idx: int,
    seed: int,
    group_num: int,
    config: Dict[str, Any],
    output_dir: str,
) -> Dict[str, Any]:
    group_dir = os.path.join(
        output_dir, "samples", f"sample_{sample_idx:05d}", f"group_{group_num:02d}"
    )
    ensure_dir(group_dir)

    print(f"\n{'=' * 60}")
    print(f"Sample {sample_idx:05d} seed={seed} Group {group_num} Tree Search")
    print(f"{'=' * 60}")

    root_branch = Branch(
        branch_id="0",
        attempt_num=1,
        depth=1,
        parent_id=None,
        rollback_step=None,
        rollback_experience=None,
    )

    all_branches: Dict[str, Branch] = {"0": root_branch}
    bfs_queue: Deque[str] = deque(["0"])
    attempt_counter: Dict[str, int] = {"count": 1}

    success_branches: List[Branch] = []
    first_try_success = False

    while bfs_queue:
        branch_id = bfs_queue.popleft()
        branch = all_branches[branch_id]

        if branch.status != "pending":
            continue

        print(f"  Branch {branch_id} (attempt={branch.attempt_num}, depth={branch.depth})")

        updated_branch, new_children = execute_branch(
            branch=branch,
            seed=seed,
            config=config,
            attempt_counter=attempt_counter,
        )
        all_branches[branch_id] = updated_branch

        branch_data = {
            "sample_idx": sample_idx,
            "seed": seed,
            "attempt_num": updated_branch.attempt_num,
            "branch_id": updated_branch.branch_id,
            "depth": updated_branch.depth,
            "parent_id": updated_branch.parent_id,
            "rollback_step": updated_branch.rollback_step,
            "rollback_experience": updated_branch.rollback_experience,
            "rollback_prompt": updated_branch.rollback_prompt,
            "rollback_model_output": updated_branch.rollback_model_output,
            "reflection_step": updated_branch.reflection_step,
            "reflection_experience": updated_branch.reflection_experience,
            "reflection_prompt": updated_branch.reflection_prompt,
            "reflection_model_output": updated_branch.reflection_model_output,
            "status": updated_branch.status,
            "current_step": updated_branch.current_step,
            "total_reward": updated_branch.total_reward,
            "success": updated_branch.success,
            "action_sequence": updated_branch.action_sequence,
            "detailed_steps": updated_branch.detailed_steps,
            "children": updated_branch.children,
            "start_time": updated_branch.start_time,
            "end_time": updated_branch.end_time,
            "failure_reason": updated_branch.failure_reason,
            "error": updated_branch.error,
        }
        dump_json(
            os.path.join(group_dir, f"attempt_{updated_branch.attempt_num:03d}.json"),
            branch_data,
        )

        if updated_branch.success:
            success_branches.append(updated_branch)
            if updated_branch.attempt_num == 1:
                first_try_success = True
                print("  First attempt succeeded. Stopping BFS for this group.")
                break
            if len(success_branches) >= 3:
                print("  Reached 3 successful branches. Stopping BFS for this group.")
                break

        for child in new_children:
            all_branches[child.branch_id] = child
            bfs_queue.append(child.branch_id)

        if len(all_branches) >= config.get("max_branches", 50):
            print(f"  Max branches ({config['max_branches']}) reached. Stopping BFS.")
            break

    summary = {
        "sample_idx": sample_idx,
        "seed": seed,
        "group_num": group_num,
        "success": len(success_branches) > 0,
        "success_count": len(success_branches),
        "success_attempt_nums": [branch.attempt_num for branch in success_branches],
        "first_try_success": first_try_success,
        "total_attempts": len(all_branches),
        "timestamp": now_iso(),
        "attempts": {
            branch_id: {
                "attempt_num": branch.attempt_num,
                "depth": branch.depth,
                "status": branch.status,
                "steps": branch.current_step,
                "success": branch.success,
                "children": branch.children,
            }
            for branch_id, branch in all_branches.items()
        },
    }
    dump_json(os.path.join(group_dir, "group_summary.json"), summary)

    status_marker = "SUCCESS" if summary["success"] else "FAIL"
    print(
        f"  {status_marker} sample {sample_idx:05d} group {group_num}: "
        f"{len(success_branches)} success / {len(all_branches)} attempts"
    )
    return summary


def _group_worker(args_tuple: Tuple[Any, ...]) -> Dict[str, Any]:
    sample_idx, seed, group_num, config, output_dir = args_tuple
    try:
        return execute_group_search(sample_idx, seed, group_num, config, output_dir)
    except Exception as exc:
        traceback.print_exc()
        return {
            "sample_idx": sample_idx,
            "seed": seed,
            "group_num": group_num,
            "success": False,
            "first_try_success": False,
            "error": str(exc),
        }


def select_seed_subset(
    seeds_path: str,
    split: str,
    subset_size: int,
    subset_seed: int,
    max_samples: Optional[int] = None,
) -> List[Dict[str, int]]:
    with open(seeds_path, "r", encoding="utf-8") as f:
        seed_data = json.load(f)

    split_seeds: List[int] = seed_data[split]
    indexed_seeds = list(enumerate(split_seeds))
    rng = random.Random(subset_seed)

    if subset_size > 0 and subset_size < len(indexed_seeds):
        selected = rng.sample(indexed_seeds, subset_size)
    else:
        selected = indexed_seeds

    selected.sort(key=lambda item: item[0])

    if max_samples is not None:
        selected = selected[:max_samples]

    return [
        {
            "sample_idx": new_idx,
            "source_index": source_idx,
            "seed": seed,
        }
        for new_idx, (source_idx, seed) in enumerate(selected)
    ]


def batch_collect_data(args: argparse.Namespace) -> None:
    ensure_dir(args.output_dir)

    selected_samples = select_seed_subset(
        seeds_path=args.seeds,
        split=args.split,
        subset_size=args.subset_size,
        subset_seed=args.subset_seed,
        max_samples=args.max_samples,
    )
    seeds = [item["seed"] for item in selected_samples]
    n = len(seeds)
    num_groups: int = args.num_groups

    config = {
        "model": args.model,
        "base_url": args.base_url,
        "api_key": args.api_key or os.getenv("OPENAI_API_KEY", "EMPTY"),
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "max_steps": args.max_steps,
        "dim_room": args.dim_room,
        "num_boxes": args.num_boxes,
        "search_depth": args.search_depth,
        "max_depth": args.max_depth,
        "max_branches": args.max_branches,
        "history_length": args.history_length,
        "num_groups": num_groups,
        "split": args.split,
        "subset_size": args.subset_size,
        "subset_seed": args.subset_seed,
    }

    manifest_path = os.path.join(args.output_dir, "selected_seed_manifest.json")
    dump_json(
        manifest_path,
        {
            "timestamp": now_iso(),
            "seeds_file": args.seeds,
            "split": args.split,
            "subset_size": args.subset_size,
            "subset_seed": args.subset_seed,
            "selected_samples": selected_samples,
        },
    )

    print("=" * 70)
    print("Sokoban rollback collection")
    print("=" * 70)
    print(f"  model          : {config['model']}")
    print(f"  base_url       : {config['base_url']}")
    print(f"  split          : {args.split}")
    print(f"  subset_size    : {args.subset_size}")
    print(f"  subset_seed    : {args.subset_seed}")
    print(f"  selected_count : {n}")
    print(f"  manifest       : {manifest_path}")
    print(f"  num_groups     : {num_groups}")
    print(f"  max_steps      : {config['max_steps']}")
    print(f"  history_length : {config['history_length']}")
    print(f"  periodic steps : {PERIODIC_REGRET_STEPS}")
    print(f"  max_depth      : {config['max_depth']}")
    print(f"  max_branches   : {config['max_branches']}")
    print(f"  workers        : {args.workers}")
    print(f"  output_dir     : {args.output_dir}")
    print("=" * 70)

    job_queue: List[Tuple[Any, ...]] = [
        (sample_info["sample_idx"], sample_info["seed"], group_num, config, args.output_dir)
        for group_num in range(1, num_groups + 1)
        for sample_info in selected_samples
    ]
    total_jobs = len(job_queue)
    print(f"  total_jobs     : {total_jobs}")
    print("=" * 70)

    sample_group_results: Dict[int, List[Dict[str, Any]]] = {
        item["sample_idx"]: [] for item in selected_samples
    }
    successful_samples: Set[int] = set()
    completed_jobs = 0
    skipped_jobs = 0

    in_flight: Dict[Any, Tuple[int, int]] = {}
    job_iter = iter(job_queue)

    def submit_next(executor: ProcessPoolExecutor) -> None:
        nonlocal skipped_jobs
        for job in job_iter:
            sample_idx = job[0]
            group_num = job[2]
            if sample_idx in successful_samples:
                skipped_jobs += 1
                print(f"  skip sample {sample_idx:05d} group {group_num} (already solved)")
                continue
            future = executor.submit(_group_worker, job)
            in_flight[future] = (sample_idx, group_num)
            return

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for _ in range(args.workers):
            submit_next(executor)

        while in_flight:
            for future in as_completed(list(in_flight.keys())):
                sample_idx, group_num = in_flight.pop(future)
                result = future.result()
                completed_jobs += 1
                sample_group_results[sample_idx].append(result)

                if result.get("first_try_success") or result.get("success"):
                    successful_samples.add(sample_idx)

                group_status = "SUCCESS" if result.get("success") else "FAIL"
                print(
                    f"  [{completed_jobs}/{max(1, total_jobs - skipped_jobs)}] "
                    f"{group_status} sample {sample_idx:05d} group {group_num} "
                    f"attempts={result.get('total_attempts', '?')} "
                    f"| solved_samples={len(successful_samples)}/{n}"
                )

                submit_next(executor)
                break

    all_sample_summaries: List[Dict[str, Any]] = []
    for sample_info in selected_samples:
        sample_idx = sample_info["sample_idx"]
        seed = sample_info["seed"]
        group_results = sample_group_results[sample_idx]
        any_success = any(result.get("success") for result in group_results)
        first_try_success = any(result.get("first_try_success") for result in group_results)
        all_sample_summaries.append(
            {
                "sample_idx": sample_idx,
                "seed": seed,
                "source_index": sample_info["source_index"],
                "success": any_success,
                "first_try_success": first_try_success,
                "groups_run": len(group_results),
                "groups_success": sum(1 for result in group_results if result.get("success")),
                "group_results": group_results,
            }
        )

    succeeded = sum(1 for item in all_sample_summaries if item["success"])
    first_try_total = sum(1 for item in all_sample_summaries if item["first_try_success"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_summary = {
        "timestamp": timestamp,
        "config": config,
        "total_samples": n,
        "successful_samples": succeeded,
        "first_try_success_samples": first_try_total,
        "sample_success_rate": succeeded / n if n else 0.0,
        "total_jobs_run": completed_jobs,
        "total_jobs_skipped": skipped_jobs,
        "results": all_sample_summaries,
    }
    summary_path = os.path.join(args.output_dir, f"final_summary_{timestamp}.json")
    dump_json(summary_path, final_summary)

    print("\n" + "=" * 70)
    print("Collection finished")
    print("=" * 70)
    print(f"  total_samples         : {n}")
    print(f"  successful_samples    : {succeeded}")
    print(f"  first_try_success     : {first_try_total}")
    print(f"  jobs_run              : {completed_jobs}")
    print(f"  jobs_skipped          : {skipped_jobs}")
    print(f"  final_summary         : {summary_path}")


# -----------------------------------------------------------------------------
# Sampling helpers
# -----------------------------------------------------------------------------

def load_all_attempts_in_group(group_dir: Path) -> Dict[str, dict]:
    all_attempts: Dict[str, dict] = {}
    for attempt_file in group_dir.iterdir():
        if not attempt_file.name.startswith("attempt_") or attempt_file.suffix != ".json":
            continue
        try:
            data = load_json(attempt_file)
        except Exception as exc:
            print(f"Error loading {attempt_file}: {exc}")
            continue

        branch_id = data.get("branch_id")
        if branch_id is not None:
            all_attempts[branch_id] = data
    return all_attempts


def restore_detailed_steps_recursive(
    attempt_data: dict,
    all_attempts: Dict[str, dict],
    cache: Optional[Dict[str, List[dict]]] = None,
) -> List[dict]:
    cache = cache or {}
    branch_id = attempt_data.get("branch_id")
    if branch_id in cache:
        return copy.deepcopy(cache[branch_id])

    detailed_steps = copy.deepcopy(attempt_data.get("detailed_steps", []))
    rollback_step = attempt_data.get("rollback_step")
    parent_id = attempt_data.get("parent_id")

    if rollback_step is None or not parent_id or parent_id not in all_attempts:
        detailed_steps.sort(key=lambda step: step.get("step", 0))
        if branch_id is not None:
            cache[branch_id] = copy.deepcopy(detailed_steps)
        return detailed_steps

    parent_steps = {
        step.get("step"): step
        for step in restore_detailed_steps_recursive(all_attempts[parent_id], all_attempts, cache)
    }

    restored: List[dict] = []
    for step_data in detailed_steps:
        step_num = step_data.get("step", 0)
        if step_num < rollback_step and (not step_data.get("prompt") or not step_data.get("model_output")):
            parent_step = parent_steps.get(step_num)
            if parent_step:
                merged = copy.deepcopy(parent_step)
                merged.update({k: v for k, v in step_data.items() if v is not None})
                restored.append(merged)
                continue
        restored.append(step_data)

    restored.sort(key=lambda step: step.get("step", 0))
    if branch_id is not None:
        cache[branch_id] = copy.deepcopy(restored)
    return restored


def get_complete_detailed_steps(
    attempt_data: dict,
    all_attempts: Dict[str, dict],
) -> List[dict]:
    detailed_steps = attempt_data.get("detailed_steps", [])
    rollback_step = attempt_data.get("rollback_step")

    if rollback_step is None:
        return sorted(copy.deepcopy(detailed_steps), key=lambda step: step.get("step", 0))

    missing_prefix = any(
        step.get("step", 0) < rollback_step and (not step.get("prompt") or not step.get("model_output"))
        for step in detailed_steps
    )
    if not missing_prefix:
        return sorted(copy.deepcopy(detailed_steps), key=lambda step: step.get("step", 0))

    return restore_detailed_steps_recursive(attempt_data, all_attempts)


def build_trajectory_samples(
    attempt_data: dict,
    all_attempts: Dict[str, dict],
    sample_rate: float,
    rng: random.Random,
    remove_experience: bool,
    meta: Dict[str, Any],
) -> List[Dict[str, Any]]:
    detailed_steps = get_complete_detailed_steps(attempt_data, all_attempts)
    valid_steps = [
        step for step in detailed_steps if step.get("prompt") and step.get("model_output")
    ]
    sampled_steps = sample_steps(valid_steps, sample_rate, rng)

    rows: List[Dict[str, Any]] = []
    for step in sampled_steps:
        prompt = step["prompt"]
        if remove_experience:
            prompt = remove_experience_from_prompt(prompt)
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": step["model_output"]},
                ],
                "data_type": "trajectory",
                "step": step.get("step"),
                **meta,
            }
        )
    return rows


def build_reflection_chain(
    successful_attempt: dict,
    all_attempts: Dict[str, dict],
) -> List[dict]:
    chain: List[dict] = []
    current = successful_attempt
    while current.get("parent_id"):
        reflection_prompt = current.get("reflection_prompt") or current.get("rollback_prompt")
        reflection_output = current.get("reflection_model_output") or current.get("rollback_model_output")
        if reflection_prompt and reflection_output:
            chain.append(current)

        parent_id = current.get("parent_id")
        if not parent_id or parent_id not in all_attempts:
            break
        current = all_attempts[parent_id]

    chain.reverse()
    return chain


def build_reflection_samples(
    successful_attempt: dict,
    all_attempts: Dict[str, dict],
    meta: Dict[str, Any],
) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    seen: Set[Tuple[Any, ...]] = set()

    for reflection_branch in build_reflection_chain(successful_attempt, all_attempts):
        branch_id = reflection_branch.get("branch_id")
        dedupe_key = (
            meta.get("sample_idx"),
            meta.get("group"),
            branch_id,
            "reflection",
        )
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        prompt = reflection_branch.get("reflection_prompt") or reflection_branch.get("rollback_prompt")
        output = reflection_branch.get("reflection_model_output") or reflection_branch.get("rollback_model_output")
        if not prompt or not output:
            continue

        samples.append(
            {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": output},
                ],
                "data_type": "reflection",
                "reflection_step": reflection_branch.get("reflection_step") or reflection_branch.get("rollback_step"),
                "reflection_experience": reflection_branch.get("reflection_experience")
                or reflection_branch.get("rollback_experience"),
                "reflection_branch_id": branch_id,
                "reflection_parent_id": reflection_branch.get("parent_id"),
                **meta,
            }
        )

    return samples


def load_group_summary(group_dir: Path) -> Optional[dict]:
    summary_path = group_dir / "group_summary.json"
    if not summary_path.exists():
        return None
    try:
        return load_json(summary_path)
    except Exception as exc:
        print(f"Error reading {summary_path}: {exc}")
        return None


def choose_first_try_success_attempt(
    sample_dir: Path,
    rng: random.Random,
) -> Optional[Tuple[Path, dict]]:
    candidates: List[Tuple[Path, dict]] = []

    for group_dir in sorted(sample_dir.iterdir()):
        if not group_dir.is_dir() or not group_dir.name.startswith("group"):
            continue

        summary = load_group_summary(group_dir)
        if not summary or not summary.get("success") or not summary.get("first_try_success"):
            continue

        attempt_file = group_dir / "attempt_001.json"
        if not attempt_file.exists():
            continue

        try:
            attempt_data = load_json(attempt_file)
        except Exception as exc:
            print(f"Error reading {attempt_file}: {exc}")
            continue

        if attempt_data.get("success"):
            candidates.append((group_dir, attempt_data))

    if not candidates:
        return None
    return rng.choice(candidates)


def gather_non_first_success_attempts(sample_dir: Path) -> List[Tuple[Path, dict, Dict[str, dict]]]:
    successful_attempts: List[Tuple[Path, dict, Dict[str, dict]]] = []

    for group_dir in sorted(sample_dir.iterdir()):
        if not group_dir.is_dir() or not group_dir.name.startswith("group"):
            continue

        summary = load_group_summary(group_dir)
        if not summary or not summary.get("success"):
            continue

        all_attempts = load_all_attempts_in_group(group_dir)
        for attempt_num in summary.get("success_attempt_nums", []):
            attempt_file = group_dir / f"attempt_{attempt_num:03d}.json"
            if not attempt_file.exists():
                continue
            try:
                attempt_data = load_json(attempt_file)
            except Exception as exc:
                print(f"Error reading {attempt_file}: {exc}")
                continue
            if attempt_data.get("success"):
                successful_attempts.append((group_dir, attempt_data, all_attempts))

    return successful_attempts


def collect_data_from_directory(
    data_dir: str,
    sample_rate: float = DEFAULT_SAMPLE_RATE,
    output_file: str = "sokoban_training_data.parquet",
    sampling_seed: int = DEFAULT_SAMPLE_SEED,
    sample_reflection: bool = False,
) -> None:
    rng = random.Random(sampling_seed)
    samples_path = resolve_samples_dir(data_dir)
    sample_dirs = sorted(
        [
            path
            for path in samples_path.iterdir()
            if path.is_dir() and path.name.startswith("sample_")
        ]
    )

    print(f"Found {len(sample_dirs)} sample directories in {samples_path}")

    rows: List[Dict[str, Any]] = []
    task_stats = {
        "discarded_all_failed": 0,
        "first_try_success": 0,
        "non_first_try_success": 0,
    }
    row_stats = {
        "first_try_trajectory": 0,
        "non_first_try_trajectory": 0,
        "non_first_try_reflection": 0,
    }

    for sample_dir in maybe_tqdm(sample_dirs, desc="Processing samples"):
        try:
            sample_idx = int(sample_dir.name.split("_")[-1])
        except ValueError:
            sample_idx = -1

        first_try_choice = choose_first_try_success_attempt(sample_dir, rng)
        if first_try_choice is not None:
            group_dir, attempt_data = first_try_choice
            task_stats["first_try_success"] += 1
            group_attempts = load_all_attempts_in_group(group_dir)
            meta = {
                "category": "first_try_success",
                "sample_idx": sample_idx,
                "group": normalize_group_name(group_dir),
                "attempt_num": attempt_data.get("attempt_num"),
                "branch_id": attempt_data.get("branch_id"),
            }
            sample_rows = build_trajectory_samples(
                attempt_data=attempt_data,
                all_attempts=group_attempts,
                sample_rate=sample_rate,
                rng=rng,
                remove_experience=False,
                meta=meta,
            )
            rows.extend(sample_rows)
            row_stats["first_try_trajectory"] += len(sample_rows)
            continue

        successful_attempts = gather_non_first_success_attempts(sample_dir)
        if not successful_attempts:
            task_stats["discarded_all_failed"] += 1
            continue

        task_stats["non_first_try_success"] += 1
        selected_attempts = rng.sample(
            successful_attempts,
            min(3, len(successful_attempts)),
        )

        seen_reflections: Set[Tuple[Any, ...]] = set()
        for group_dir, attempt_data, all_attempts in selected_attempts:
            branch_meta = {
                "category": "non_first_try_success",
                "sample_idx": sample_idx,
                "group": normalize_group_name(group_dir),
                "attempt_num": attempt_data.get("attempt_num"),
                "branch_id": attempt_data.get("branch_id"),
            }

            trajectory_rows = build_trajectory_samples(
                attempt_data=attempt_data,
                all_attempts=all_attempts,
                sample_rate=sample_rate,
                rng=rng,
                remove_experience=True,
                meta=branch_meta,
            )
            rows.extend(trajectory_rows)
            row_stats["non_first_try_trajectory"] += len(trajectory_rows)

            if sample_reflection:
                reflection_rows = build_reflection_samples(
                    successful_attempt=attempt_data,
                    all_attempts=all_attempts,
                    meta=branch_meta,
                )
                for reflection_row in reflection_rows:
                    dedupe_key = (
                        reflection_row.get("sample_idx"),
                        reflection_row.get("group"),
                        reflection_row.get("reflection_branch_id"),
                    )
                    if dedupe_key in seen_reflections:
                        continue
                    seen_reflections.add(dedupe_key)
                    rows.append(reflection_row)
                    row_stats["non_first_try_reflection"] += 1

    total_rows = len(rows)
    total_traj = row_stats["first_try_trajectory"] + row_stats["non_first_try_trajectory"]
    total_reflection = row_stats["non_first_try_reflection"]

    print("\n" + "=" * 64)
    print("Sampling statistics")
    print("=" * 64)
    print(f"  sample_reflection      : {sample_reflection}")
    print(f"  discarded_all_failed   : {task_stats['discarded_all_failed']}")
    print(f"  first_try_success      : {task_stats['first_try_success']}")
    print(f"  non_first_try_success  : {task_stats['non_first_try_success']}")
    print("  " + "-" * 56)
    print(f"  first_try_trajectory   : {row_stats['first_try_trajectory']}")
    print(f"  non_first_try_trajectory: {row_stats['non_first_try_trajectory']}")
    print(f"  non_first_try_reflection: {row_stats['non_first_try_reflection']}")
    print("  " + "-" * 56)
    print(f"  total_trajectory_rows  : {total_traj}")
    print(f"  total_reflection_rows  : {total_reflection}")
    print(f"  total_rows             : {total_rows}")
    print("=" * 64)

    if not rows:
        print("No samples collected.")
        return

    try:
        from datasets import Dataset  # ty: ignore[unresolved-import]
    except ImportError as exc:
        raise ImportError("Please install datasets first: pip install datasets") from exc

    ensure_dir(os.path.dirname(os.path.abspath(output_file)))
    dataset = Dataset.from_list(rows)
    dataset.to_parquet(output_file)

    print(f"Dataset saved to {output_file}")
    print(f"Dataset size: {len(dataset)} rows")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def add_collect_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--seeds",
        default="our/sokoban/sokoban_seeds.json",
        help="Path to the JSON seed file",
    )
    parser.add_argument(
        "--split",
        default="train",
        choices=["train", "test"],
        help="Which split to sample from",
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        default=DEFAULT_SUBSET_SIZE,
        help="Randomly sample this many examples from the chosen split",
    )
    parser.add_argument(
        "--subset-seed",
        type=int,
        default=DEFAULT_SAMPLE_SEED,
        help="Random seed used when selecting the subset of examples",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap applied after subset selection (debugging only)",
    )

    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True, help="Model name")

    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=2048)

    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--dim-room", type=int, nargs=2, default=[6, 6])
    parser.add_argument("--num-boxes", type=int, default=1)
    parser.add_argument("--search-depth", type=int, default=30)

    parser.add_argument(
        "--history-length",
        type=int,
        default=DEFAULT_HISTORY_LENGTH,
        help="Sliding window size kept in the action prompt",
    )
    parser.add_argument("--num-groups", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--max-branches", type=int, default=20)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 4),
        help="Number of worker processes",
    )
    parser.add_argument(
        "--output-dir",
        default="results/sokoban_rollback_train",
        help="Directory where collection outputs are written",
    )


def add_sample_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Collection output dir or its samples/ subdirectory",
    )
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=DEFAULT_SAMPLE_RATE,
        help="Fraction of trajectory steps to sample",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="sokoban_training_data.parquet",
        help="Output parquet file path",
    )
    parser.add_argument(
        "--sampling-seed",
        type=int,
        default=DEFAULT_SAMPLE_SEED,
        help="Random seed used during trajectory/attempt sampling",
    )
    parser.add_argument(
        "--sample-reflection",
        action="store_true",
        help="Also sample reflection rows into the output dataset",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merged Sokoban rollback collection + data sampling pipeline"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect_parser = subparsers.add_parser("collect", help="Run rollback collection only")
    add_collect_arguments(collect_parser)

    sample_parser = subparsers.add_parser("sample", help="Build training parquet from collected data")
    add_sample_arguments(sample_parser)

    pipeline_parser = subparsers.add_parser(
        "pipeline",
        help="Run rollback collection first, then build the training parquet",
    )
    add_collect_arguments(pipeline_parser)
    pipeline_parser.add_argument(
        "--sample-rate",
        type=float,
        default=DEFAULT_SAMPLE_RATE,
        help="Fraction of trajectory steps to sample",
    )
    pipeline_parser.add_argument(
        "--output",
        type=str,
        default="results/sokoban_rollback_train/sokoban_training_data.parquet",
        help="Output parquet file path",
    )
    pipeline_parser.add_argument(
        "--sampling-seed",
        type=int,
        default=DEFAULT_SAMPLE_SEED,
        help="Random seed used during trajectory/attempt sampling",
    )
    pipeline_parser.add_argument(
        "--sample-reflection",
        action="store_true",
        help="Also sample reflection rows into the output dataset",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.command == "collect":
        batch_collect_data(args)
        return

    if args.command == "sample":
        collect_data_from_directory(
            data_dir=args.data_dir,
            sample_rate=args.sample_rate,
            output_file=args.output,
            sampling_seed=args.sampling_seed,
            sample_reflection=args.sample_reflection,
        )
        return

    if args.command == "pipeline":
        batch_collect_data(args)
        collect_data_from_directory(
            data_dir=args.output_dir,
            sample_rate=args.sample_rate,
            output_file=args.output,
            sampling_seed=args.sampling_seed,
            sample_reflection=args.sample_reflection,
        )
        return

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
