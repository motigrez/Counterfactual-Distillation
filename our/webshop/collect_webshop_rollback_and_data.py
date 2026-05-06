#!/usr/bin/env python3
"""
Merged WebShop rollback collection + data sampling pipeline.

The collection side follows the Sokoban rollback script structure, but uses
WebShop goal/session indices instead of Sokoban seeds. The split file follows
the active repository WebShop split:
  - test: range(500), with 300 indices extracted by default
  - train: range(500, len(goals)), with a 5000-index rollback pool

During collection this script randomly samples 500 indices from the rollback
pool each run unless --runtime-sample-seed is supplied.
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_webshop_passk import (  # noqa: E402
    DEFAULT_DATA_SIZE,
    DEFAULT_HISTORY_LENGTH,
    DEFAULT_MAX_STEPS,
    DEFAULT_SPLIT_FILE,
    DEFAULT_TEST_SIZE,
    DEFAULT_TRAIN_POOL_SIZE,
    OpenAI,
    action_list_for_prompt,
    build_default_split,
    create_webshop_env,
    dump_json,
    ensure_dir,
    load_or_create_split_file,
    make_jsonable,
    parse_action,
    reset_webshop,
    step_webshop,
)
from agent_system.environments.prompts.webshop import (  # noqa: E402
    WEBSHOP_TEMPLATE,
    WEBSHOP_TEMPLATE_NO_HIS,
)


PERIODIC_ROLLBACK_STEPS = [5, 10]
DEFAULT_RUNTIME_SAMPLE_SIZE = 500
DEFAULT_SAMPLE_RATE = 0.3
DEFAULT_SAMPLE_SEED = 42

_THINK_RE = re.compile(r"<\s*think\s*>.*?<\s*/\s*think\s*>", re.IGNORECASE | re.DOTALL)
_STEP_RE = re.compile(r"<\s*step\s*>(.*?)<\s*/\s*step\s*>", re.IGNORECASE | re.DOTALL)
_EXPERIENCE_RE = re.compile(r"<\s*experience\s*>(.*?)<\s*/\s*experience\s*>", re.IGNORECASE | re.DOTALL)

_ENV_CACHE: Dict[Tuple[int, str, bool], Any] = {}
_CLIENT_CACHE: Dict[Tuple[str, str], Any] = {}


PERIODIC_ROLLBACK_TEMPLATE = """\
You are an expert autonomous agent operating in the WebShop e-commerce environment.

# Shopping task
{task_description}

You have completed {completed_steps} step(s).

# Trajectory review
Below is your full trajectory (Steps 1-{total_steps}):
{trajectory}

Assess whether there is an earlier step where:
- the chosen action was not optimal in hindsight, OR
- the search or navigation path became inefficient, OR
- an alternative search query, product page, option choice, or purchase decision could better satisfy the task.

If you identify such a step, you can go back to that step and try a different approach.

First analyze inside <think> </think> tags. Then provide:
<step>
The step number to go back to (must be between 1 and {total_steps})
</step>

<experience>
A concise 2-3 sentence summary of what you learned and what to try differently.
</experience>
"""

FAILURE_ROLLBACK_TEMPLATE = """\
You are an expert autonomous agent operating in the WebShop e-commerce environment.

# Shopping task
{task_description}

The attempt ended without exact success after {total_steps} step(s).
Failure reason: {failure_reason}
Final task score: {task_score}

# Failure analysis
Below is your full trajectory (Steps 1-{total_steps}):
{trajectory}

Analyze where the attempt went wrong. Consider whether the search query was too broad or too narrow, whether the wrong product was opened, whether a required option was missed, or whether the final purchase did not match all constraints.

First analyze inside <think> </think> tags. Then provide:
<step>
The step number to go back to (must be between 1 and {total_steps})
</step>

<experience>
A concise 2-3 sentence summary of what you learned and what to try differently.
</experience>
"""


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
    task_score: float = 0.0
    success: bool = False
    task_description: Optional[str] = None

    start_time: Optional[str] = None
    end_time: Optional[str] = None
    failure_reason: Optional[str] = None
    error: Optional[str] = None


def now_iso() -> str:
    return datetime.now().isoformat()


def maybe_tqdm(iterable: Iterable[Any], desc: str) -> Iterable[Any]:
    try:
        from tqdm import tqdm  # ty: ignore[unresolved-import]

        return tqdm(iterable, desc=desc)
    except Exception:
        return iterable


def get_env(config: Dict[str, Any]) -> Any:
    key = (int(config["env_seed"]), str(config["data_size"]), bool(config["human_goals"]))
    env = _ENV_CACHE.get(key)
    if env is None:
        env = create_webshop_env(
            env_seed=key[0],
            data_size=key[1],
            human_goals=key[2],
        )
        _ENV_CACHE[key] = env
    return env


def get_client(config: Dict[str, Any]) -> Any:
    key = (str(config["base_url"]), str(config["api_key"]))
    client = _CLIENT_CACHE.get(key)
    if client is None:
        client = OpenAI(api_key=key[1], base_url=key[0])
        _CLIENT_CACHE[key] = client
    return client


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


def build_history_context(
    history_obs: List[str],
    history_act: List[str],
    history_length: int,
) -> Tuple[str, int]:
    if history_length <= 0 or not history_act:
        return "", 0
    start = max(0, len(history_act) - history_length)
    lines = []
    for idx in range(start, len(history_act)):
        step_num = idx + 1
        lines.append(
            f"[Observation {step_num}: '{history_obs[idx]}', Action {step_num}: '{history_act[idx]}']"
        )
    return "\n".join(lines), len(lines)


def build_action_prompt(
    task_description: str,
    current_obs: str,
    available_actions: Dict[str, Any],
    history_obs: List[str],
    history_act: List[str],
    current_step: int,
    history_length: int,
    experience: Optional[str] = None,
) -> str:
    actions_text = action_list_for_prompt(available_actions)
    if current_step == 0 or history_length <= 0 or not history_act:
        prompt = WEBSHOP_TEMPLATE_NO_HIS.format(
            task_description=task_description,
            current_observation=current_obs,
            available_actions=actions_text,
        )
    else:
        history_text, valid_len = build_history_context(history_obs, history_act, history_length)
        prompt = WEBSHOP_TEMPLATE.format(
            task_description=task_description,
            step_count=current_step,
            history_length=valid_len,
            action_history=history_text,
            current_step=current_step + 1,
            current_observation=current_obs,
            available_actions=actions_text,
        )
        if len(prompt) > 13000:
            prompt = WEBSHOP_TEMPLATE_NO_HIS.format(
                task_description=task_description,
                current_observation=current_obs,
                available_actions=actions_text,
            )

    if experience:
        prompt += f"\n\nExperience from previous attempt: {experience}"

    return prompt


def remove_experience_from_prompt(prompt: str) -> str:
    return re.sub(r"\n\nExperience from previous attempt:.*$", "", prompt, flags=re.DOTALL)


def build_trajectory_str(history_obs: List[str], history_act: List[str]) -> str:
    lines = []
    for idx, (obs, act) in enumerate(zip(history_obs, history_act), start=1):
        lines.append(f"[STEP {idx}]\nObservation:\n{obs}\nAction: {act}")
    return "\n\n".join(lines)


def build_periodic_rollback_prompt(
    task_description: str,
    history_obs: List[str],
    history_act: List[str],
) -> str:
    total_steps = len(history_act)
    return PERIODIC_ROLLBACK_TEMPLATE.format(
        task_description=task_description,
        completed_steps=total_steps,
        total_steps=total_steps,
        trajectory=build_trajectory_str(history_obs, history_act),
    )


def build_failure_rollback_prompt(
    task_description: str,
    history_obs: List[str],
    history_act: List[str],
    failure_reason: str,
    task_score: float,
) -> str:
    total_steps = len(history_act)
    return FAILURE_ROLLBACK_TEMPLATE.format(
        task_description=task_description,
        total_steps=total_steps,
        failure_reason=failure_reason,
        task_score=f"{task_score:.4f}",
        trajectory=build_trajectory_str(history_obs, history_act),
    )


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
        action_sequence=list(parent_branch.action_sequence[: rollback_step - 1]),
        detailed_steps=copy_prefix_steps(parent_branch.detailed_steps, rollback_step),
    )
    parent_branch.children.append(child_id)
    return child


def execute_branch(
    branch: Branch,
    goal_idx: int,
    config: Dict[str, Any],
    attempt_counter: Dict[str, int],
) -> Tuple[Branch, List[Branch]]:
    branch.status = "running"
    branch.start_time = now_iso()
    new_branches: List[Branch] = []

    env = get_env(config)
    client = get_client(config)

    max_steps: int = config["max_steps"]
    model: str = config["model"]
    temperature: float = config["temperature"]
    max_tokens: int = config["max_tokens"]
    max_depth: int = config["max_depth"]
    history_length: int = config["history_length"]

    try:
        obs_text, task, info = reset_webshop(env, goal_idx)
        branch.task_description = task
        history_obs: List[str] = []
        history_act: List[str] = []
        total_reward = 0.0
        task_score = 0.0
        done = False

        for action_text in branch.action_sequence:
            obs_before = obs_text
            history_obs.append(obs_before)
            history_act.append(action_text)
            obs_text, reward, done, info = step_webshop(env, action_text, task)
            total_reward += float(reward)
            task_score = float(info.get("task_score", task_score))
            if done:
                break

        branch.current_step = len(branch.action_sequence)

        if done:
            branch.success = bool(info.get("won", False))
            branch.total_reward = total_reward
            branch.task_score = task_score
            branch.status = "success" if branch.success else "failed"
            branch.failure_reason = None if branch.success else "done_during_replay"
            branch.end_time = now_iso()
            return branch, new_branches

        branch_experience = branch.rollback_experience if branch.rollback_step is not None else None
        triggered_periodic: Set[int] = set()

        while not done and branch.current_step < max_steps:
            obs_before = obs_text
            step_idx = branch.current_step + 1
            available_before = make_jsonable(info.get("available_actions", {}))

            prompt = build_action_prompt(
                task_description=task,
                current_obs=obs_before,
                available_actions=info["available_actions"],
                history_obs=history_obs,
                history_act=history_act,
                current_step=branch.current_step,
                history_length=history_length,
                experience=branch_experience,
            )

            action_text = ""
            action_valid = False
            response_text = ""
            for _ in range(3):
                response_text = call_model(client, model, prompt, temperature, max_tokens)
                action_text, action_valid = parse_action(response_text)
                if action_valid:
                    break

            history_obs.append(obs_before)
            history_act.append(action_text)
            branch.action_sequence.append(action_text)

            obs_text, reward, done, info = step_webshop(env, action_text, task)
            total_reward += float(reward)
            task_score = float(info.get("task_score", task_score))
            branch.current_step += 1

            branch.detailed_steps.append(
                {
                    "step": step_idx,
                    "goal_idx": goal_idx,
                    "task_description": task,
                    "obs_before": obs_before,
                    "prompt": prompt,
                    "model_output": response_text,
                    "action_text": action_text,
                    "action_valid": action_valid,
                    "available_actions_before": available_before,
                    "obs_after": obs_text,
                    "reward": float(reward),
                    "task_score": task_score,
                    "done": bool(done),
                    "info": make_jsonable(info),
                    "replayed": False,
                    "from_rollback": branch.rollback_step is not None,
                    "rollback_experience": branch.rollback_experience,
                    "experience_in_prompt": bool(branch_experience),
                }
            )

            if done:
                break

            if branch.depth < max_depth and branch.current_step in PERIODIC_ROLLBACK_STEPS:
                if branch.current_step not in triggered_periodic:
                    triggered_periodic.add(branch.current_step)
                    rollback_prompt = build_periodic_rollback_prompt(task, history_obs, history_act)
                    rollback_output = call_model(client, model, rollback_prompt, temperature, max_tokens)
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
        branch.task_score = task_score
        branch.status = "success" if branch.success else "failed"
        if not branch.success:
            branch.failure_reason = "done_without_exact_success" if done else "max_steps_exhausted"
        branch.end_time = now_iso()

        if not branch.success and history_act and branch.depth < max_depth:
            rollback_prompt = build_failure_rollback_prompt(
                task_description=task,
                history_obs=history_obs,
                history_act=history_act,
                failure_reason=branch.failure_reason or "failed",
                task_score=task_score,
            )
            rollback_output = call_model(client, model, rollback_prompt, temperature, max_tokens)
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
    goal_idx: int,
    group_num: int,
    config: Dict[str, Any],
    output_dir: str,
) -> Dict[str, Any]:
    group_dir = os.path.join(
        output_dir, "samples", f"sample_{sample_idx:05d}", f"group_{group_num:02d}"
    )
    ensure_dir(group_dir)

    print(f"\n{'=' * 60}")
    print(f"Sample {sample_idx:05d} goal_idx={goal_idx} Group {group_num} Tree Search")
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
            goal_idx=goal_idx,
            config=config,
            attempt_counter=attempt_counter,
        )
        all_branches[branch_id] = updated_branch

        branch_data = {
            "sample_idx": sample_idx,
            "goal_idx": goal_idx,
            "task_description": updated_branch.task_description,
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
            "task_score": updated_branch.task_score,
            "success": updated_branch.success,
            "action_sequence": updated_branch.action_sequence,
            "detailed_steps": updated_branch.detailed_steps,
            "children": updated_branch.children,
            "start_time": updated_branch.start_time,
            "end_time": updated_branch.end_time,
            "failure_reason": updated_branch.failure_reason,
            "error": updated_branch.error,
        }
        dump_json(os.path.join(group_dir, f"attempt_{updated_branch.attempt_num:03d}.json"), branch_data)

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
        "goal_idx": goal_idx,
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
                "task_score": branch.task_score,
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
    sample_idx, goal_idx, group_num, config, output_dir = args_tuple
    try:
        return execute_group_search(sample_idx, goal_idx, group_num, config, output_dir)
    except Exception as exc:
        traceback.print_exc()
        return {
            "sample_idx": sample_idx,
            "goal_idx": goal_idx,
            "group_num": group_num,
            "success": False,
            "first_try_success": False,
            "error": str(exc),
        }


def load_goal_pool(args: argparse.Namespace) -> List[int]:
    split_data = load_or_create_split_file(
        split_file=args.split_file,
        train_pool_size=args.train_pool_size,
        test_size=args.test_size,
    )
    pool = split_data.get("rollback_train")
    if pool is None:
        raise KeyError(f"{args.split_file} does not contain rollback_train")
    return [int(entry.get("goal_idx", entry.get("index")) if isinstance(entry, dict) else entry) for entry in pool]


def select_runtime_samples(args: argparse.Namespace) -> List[Dict[str, int]]:
    goal_pool = load_goal_pool(args)
    indexed_goals = list(enumerate(goal_pool))
    rng = random.Random(args.runtime_sample_seed) if args.runtime_sample_seed is not None else random.Random()

    if args.runtime_sample_size > 0 and args.runtime_sample_size < len(indexed_goals):
        selected = rng.sample(indexed_goals, args.runtime_sample_size)
    else:
        selected = indexed_goals

    selected.sort(key=lambda item: item[0])
    if args.max_samples is not None:
        selected = selected[: args.max_samples]

    return [
        {
            "sample_idx": new_idx,
            "source_index": source_index,
            "goal_idx": goal_idx,
        }
        for new_idx, (source_index, goal_idx) in enumerate(selected)
    ]


def batch_collect_data(args: argparse.Namespace) -> None:
    ensure_dir(args.output_dir)
    selected_samples = select_runtime_samples(args)
    n = len(selected_samples)
    num_groups = args.num_groups

    config = {
        "model": args.model,
        "base_url": args.base_url,
        "api_key": args.api_key or os.getenv("OPENAI_API_KEY", "EMPTY"),
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "max_steps": args.max_steps,
        "history_length": args.history_length,
        "max_depth": args.max_depth,
        "max_branches": args.max_branches,
        "num_groups": num_groups,
        "split_file": args.split_file,
        "train_pool_size": args.train_pool_size,
        "runtime_sample_size": args.runtime_sample_size,
        "runtime_sample_seed": args.runtime_sample_seed,
        "env_seed": args.env_seed,
        "data_size": args.data_size,
        "human_goals": args.human_goals,
    }

    manifest_path = os.path.join(args.output_dir, "selected_goal_manifest.json")
    dump_json(
        manifest_path,
        {
            "timestamp": now_iso(),
            "split_file": args.split_file,
            "repository_split_logic": build_default_split(0, 0)["metadata"]["repository_split_logic"],
            "runtime_sample_size": args.runtime_sample_size,
            "runtime_sample_seed": args.runtime_sample_seed,
            "selected_samples": selected_samples,
        },
    )

    print("=" * 70)
    print("WebShop rollback collection")
    print("=" * 70)
    print(f"  model               : {config['model']}")
    print(f"  base_url            : {config['base_url']}")
    print(f"  split_file          : {args.split_file}")
    print(f"  train_pool_size     : {args.train_pool_size}")
    print(f"  runtime_sample_size : {args.runtime_sample_size}")
    print(f"  runtime_sample_seed : {args.runtime_sample_seed}")
    print(f"  selected_count      : {n}")
    print(f"  manifest            : {manifest_path}")
    print(f"  data_size           : {args.data_size}")
    print(f"  env_seed            : {args.env_seed}")
    print(f"  num_groups          : {num_groups}")
    print(f"  max_steps           : {args.max_steps}")
    print(f"  history_length      : {args.history_length}")
    print(f"  periodic steps      : {PERIODIC_ROLLBACK_STEPS}")
    print(f"  max_depth           : {args.max_depth}")
    print(f"  max_branches        : {args.max_branches}")
    print(f"  workers             : {args.workers}")
    print(f"  output_dir          : {args.output_dir}")
    print("=" * 70)

    job_queue: List[Tuple[Any, ...]] = [
        (sample_info["sample_idx"], sample_info["goal_idx"], group_num, config, args.output_dir)
        for group_num in range(1, num_groups + 1)
        for sample_info in selected_samples
    ]
    total_jobs = len(job_queue)
    print(f"  total_jobs          : {total_jobs}")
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

    sample_by_idx = {item["sample_idx"]: item for item in selected_samples}
    all_sample_summaries: List[Dict[str, Any]] = []
    for sample_idx in sorted(sample_group_results):
        sample_info = sample_by_idx[sample_idx]
        group_results = sample_group_results[sample_idx]
        any_success = any(result.get("success") for result in group_results)
        first_try_success = any(result.get("first_try_success") for result in group_results)
        all_sample_summaries.append(
            {
                "sample_idx": sample_idx,
                "goal_idx": sample_info["goal_idx"],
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
    summary_path = os.path.join(args.output_dir, f"final_summary_{timestamp}.json")
    dump_json(
        summary_path,
        {
            "timestamp": timestamp,
            "config": config,
            "total_samples": n,
            "successful_samples": succeeded,
            "first_try_success_samples": first_try_total,
            "sample_success_rate": succeeded / n if n else 0.0,
            "total_jobs_run": completed_jobs,
            "total_jobs_skipped": skipped_jobs,
            "results": all_sample_summaries,
        },
    )

    print("\n" + "=" * 70)
    print("Collection finished")
    print("=" * 70)
    print(f"  total_samples      : {n}")
    print(f"  successful_samples : {succeeded}")
    print(f"  first_try_success  : {first_try_total}")
    print(f"  jobs_run           : {completed_jobs}")
    print(f"  jobs_skipped       : {skipped_jobs}")
    print(f"  final_summary      : {summary_path}")


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_samples_dir(data_dir: str) -> Path:
    path = Path(data_dir)
    if (path / "samples").is_dir():
        return path / "samples"
    return path


def normalize_group_name(group_dir: Path) -> str:
    return group_dir.name


def sample_steps(steps: List[dict], sample_rate: float, rng: random.Random) -> List[dict]:
    if not steps:
        return []
    count = max(1, int(len(steps) * sample_rate))
    return rng.sample(steps, min(count, len(steps)))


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


def get_complete_detailed_steps(attempt_data: dict, all_attempts: Dict[str, dict]) -> List[dict]:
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
    valid_steps = [
        step
        for step in get_complete_detailed_steps(attempt_data, all_attempts)
        if step.get("prompt") and step.get("model_output")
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


def build_reflection_chain(successful_attempt: dict, all_attempts: Dict[str, dict]) -> List[dict]:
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
        dedupe_key = (meta.get("sample_idx"), meta.get("group"), branch_id, "reflection")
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


def choose_first_try_success_attempt(sample_dir: Path, rng: random.Random) -> Optional[Tuple[Path, dict]]:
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


def write_rows_json(rows: List[Dict[str, Any]], json_output: Optional[str]) -> None:
    if not json_output:
        return
    dump_json(json_output, rows)
    print(f"JSON dataset saved to {json_output}")


def collect_data_from_directory(
    data_dir: str,
    sample_rate: float,
    output_file: str,
    sampling_seed: int,
    json_output: Optional[str] = None,
    sample_reflection: bool = False,
) -> None:
    rng = random.Random(sampling_seed)
    samples_path = resolve_samples_dir(data_dir)
    sample_dirs = sorted(
        path for path in samples_path.iterdir() if path.is_dir() and path.name.startswith("sample_")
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
                "goal_idx": attempt_data.get("goal_idx"),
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
        selected_attempts = rng.sample(successful_attempts, min(3, len(successful_attempts)))
        seen_reflections: Set[Tuple[Any, ...]] = set()
        for group_dir, attempt_data, all_attempts in selected_attempts:
            branch_meta = {
                "category": "non_first_try_success",
                "sample_idx": sample_idx,
                "goal_idx": attempt_data.get("goal_idx"),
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
    print(f"  sample_reflection       : {sample_reflection}")
    print(f"  discarded_all_failed    : {task_stats['discarded_all_failed']}")
    print(f"  first_try_success       : {task_stats['first_try_success']}")
    print(f"  non_first_try_success   : {task_stats['non_first_try_success']}")
    print("  " + "-" * 56)
    print(f"  first_try_trajectory    : {row_stats['first_try_trajectory']}")
    print(f"  non_first_try_trajectory: {row_stats['non_first_try_trajectory']}")
    print(f"  non_first_try_reflection: {row_stats['non_first_try_reflection']}")
    print("  " + "-" * 56)
    print(f"  total_trajectory_rows   : {total_traj}")
    print(f"  total_reflection_rows   : {total_reflection}")
    print(f"  total_rows              : {total_rows}")
    print("=" * 64)

    write_rows_json(rows, json_output)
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
    print(f"Parquet dataset saved to {output_file}")
    print(f"Dataset size: {len(dataset)} rows")


def add_collect_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--split-file", default=str(DEFAULT_SPLIT_FILE))
    parser.add_argument("--train-pool-size", type=int, default=DEFAULT_TRAIN_POOL_SIZE)
    parser.add_argument("--test-size", type=int, default=DEFAULT_TEST_SIZE)
    parser.add_argument(
        "--runtime-sample-size",
        type=int,
        default=DEFAULT_RUNTIME_SAMPLE_SIZE,
        help="Randomly sample this many examples from rollback_train each run",
    )
    parser.add_argument(
        "--runtime-sample-seed",
        type=int,
        default=None,
        help="Optional deterministic seed for selecting runtime samples",
    )
    parser.add_argument("--max-samples", type=int, default=None)

    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True)

    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--history-length", type=int, default=DEFAULT_HISTORY_LENGTH)

    parser.add_argument("--env-seed", type=int, default=0)
    parser.add_argument("--data-size", choices=["small", "full"], default=DEFAULT_DATA_SIZE)
    parser.add_argument("--human-goals", action="store_true")

    parser.add_argument("--num-groups", type=int, default=4)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--max-branches", type=int, default=20)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 4))
    parser.add_argument(
        "--output-dir",
        default="our/webshop/training_data/rollback/webshop_rollback_train",
    )


def add_sample_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--sample-rate", type=float, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument(
        "--output",
        default="our/webshop/training_data/rollback/webshop_rollback_train/sft_data.parquet",
    )
    parser.add_argument("--json-output", default=None)
    parser.add_argument("--sampling-seed", type=int, default=DEFAULT_SAMPLE_SEED)
    parser.add_argument("--sample-reflection", action="store_true")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merged WebShop rollback collection + data sampling pipeline"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect_parser = subparsers.add_parser("collect", help="Run rollback collection only")
    add_collect_arguments(collect_parser)

    sample_parser = subparsers.add_parser("sample", help="Build training data from collected rollouts")
    add_sample_arguments(sample_parser)

    pipeline_parser = subparsers.add_parser(
        "pipeline",
        help="Run rollback collection first, then build the training dataset",
    )
    add_collect_arguments(pipeline_parser)
    pipeline_parser.add_argument("--sample-rate", type=float, default=DEFAULT_SAMPLE_RATE)
    pipeline_parser.add_argument(
        "--output",
        default="our/webshop/training_data/rollback/webshop_rollback_train/sft_data.parquet",
    )
    pipeline_parser.add_argument("--json-output", default=None)
    pipeline_parser.add_argument("--sampling-seed", type=int, default=DEFAULT_SAMPLE_SEED)
    pipeline_parser.add_argument("--sample-reflection", action="store_true")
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
            json_output=args.json_output,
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
            json_output=args.json_output,
            sample_reflection=args.sample_reflection,
        )
        return
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
