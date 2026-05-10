#!/usr/bin/env python3
"""ScienceWorld rollback collection and SFT data sampling for Counterfactual Distillation."""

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
from typing import Any, Deque, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_system.environments.env_package.scienceworld.envs import (  # noqa: E402
    _coerce_episode_kwargs,
    _load_scienceworld_env_cls,
)
from agent_system.environments.prompts.scienceworld import (  # noqa: E402
    SCIENCEWORLD_TEMPLATE,
    SCIENCEWORLD_TEMPLATE_NO_HIS,
)


DEFAULT_HISTORY_LENGTH = 10
DEFAULT_MAX_STEPS = 50
DEFAULT_PERIOD = 10
DEFAULT_SAMPLE_RATE = 0.3
DEFAULT_SAMPLE_SEED = 42
EXPERIENCE_MARKER = "Experience from previous attempt:"

_THINK_RE = re.compile(r"<\s*think\s*>.*?<\s*/\s*think\s*>", re.IGNORECASE | re.DOTALL)
_ACTION_RE = re.compile(
    r"[<\[(]\s*action\s*[>\])]\s*(.*?)\s*[<\[(]\s*/\s*action\s*[>\])]",
    re.IGNORECASE | re.DOTALL,
)
_STEP_RE = re.compile(r"<\s*step\s*>(.*?)<\s*/\s*step\s*>", re.IGNORECASE | re.DOTALL)
_EXPERIENCE_RE = re.compile(
    r"<\s*experience\s*>(.*?)<\s*/\s*experience\s*>",
    re.IGNORECASE | re.DOTALL,
)
_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")


PERIODIC_ROLLBACK_TEMPLATE = """\
You are an expert agent operating in the ScienceWorld environment.

# Task
{task_description}

You have completed {completed_steps} step(s).

# Trajectory review
Below is your full trajectory (Steps 1-{total_steps}):
{trajectory}

Assess whether there is an earlier step where:
- the chosen action was not optimal in hindsight, OR
- the experiment became inefficient or unproductive, OR
- a different object interaction, measurement, or procedure could better complete the task.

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
You are an expert agent operating in the ScienceWorld environment.

# Task
{task_description}

The attempt ended without success after {total_steps} step(s).
Failure reason: {failure_reason}
Final score: {task_score}

# Failure analysis
Below is your full trajectory (Steps 1-{total_steps}):
{trajectory}

Analyze where the attempt went wrong. Consider missing observations, wrong
containers, invalid action templates, or an incorrect experimental procedure.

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


def ensure_dir(path: str | Path) -> None:
    os.makedirs(path, exist_ok=True)


def dump_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def maybe_tqdm(iterable: Iterable[Any], desc: str, total: Optional[int] = None) -> Iterable[Any]:
    try:
        from tqdm import tqdm  # type: ignore[import-untyped]

        return tqdm(iterable, desc=desc, total=total)
    except Exception:
        return iterable


def make_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): make_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_jsonable(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def maybe_import_openai() -> Any:
    try:
        from openai import OpenAI  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError("Please install the openai package first: pip install openai") from exc
    return OpenAI


def call_model(client: Any, model: str, prompt: str, temperature: float, max_tokens: int) -> str:
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""
    except Exception:
        return ""


def parse_action(response: str) -> Tuple[str, bool]:
    match = _ACTION_RE.search(response or "")
    action = "look around"
    found = False
    if match:
        action = re.sub(r"\s+", " ", match.group(1)).strip().lower()
        found = bool(action)
    lowered = (response or "").lower()
    valid = bool(found and "<think>" in lowered and "</think>" in lowered and not _CHINESE_RE.search(response or ""))
    return action, valid


def parse_rollback_response(response: str) -> Tuple[Optional[int], Optional[str]]:
    if not response:
        return None, None
    text = _THINK_RE.sub("", response).strip()
    step = None
    experience = None
    step_match = _STEP_RE.search(text)
    if step_match:
        num_match = re.search(r"\d+", step_match.group(1))
        if num_match:
            step = int(num_match.group())
    experience_match = _EXPERIENCE_RE.search(text)
    if experience_match:
        experience = experience_match.group(1).strip()
    if experience and _CHINESE_RE.search(experience):
        experience = None
    return step, experience


def remove_experience_from_prompt(prompt: str) -> str:
    for pattern in (
        r"\n\nExperience from previous attempt:.*$",
        r"\n\n💡 Experience from previous attempt:.*$",
    ):
        prompt = re.sub(pattern, "", prompt, flags=re.DOTALL)
    return prompt


def load_task_specs(
    dataset_path: str,
    split: str,
    max_tasks: Optional[int],
    subset_seed: int,
    simplification_str: str,
) -> List[Dict[str, Any]]:
    with Path(dataset_path).expanduser().open("r", encoding="utf-8") as f:
        dataset = json.load(f)
    records = list(dataset.get(split, []))
    if not records:
        raise ValueError(f"No ScienceWorld records found for split `{split}` in {dataset_path}")
    rng = random.Random(subset_seed)
    rng.shuffle(records)
    if max_tasks is not None:
        records = records[:max_tasks]
    tasks = []
    for record in records:
        task = {
            "task_id": record.get("task_id", record.get("task_key", record.get("task_name"))),
            "task_name": record.get("task_name"),
            "variation": record.get("variation", record.get("var_num")),
            "simplification_str": record.get("simplification_str", simplification_str),
            "split": split,
            "data_source": record.get("data_source", f"scienceworld_{split}"),
        }
        tasks.append(task)
    return tasks


def format_prompt_list(values: List[str]) -> str:
    if not values:
        return "  - (none)"
    return "\n".join(f"  - {value}" for value in values)


def build_history(history: List[Dict[str, str]], history_length: int) -> Tuple[str, int]:
    if history_length <= 0 or not history:
        return "", 0
    start = max(0, len(history) - history_length)
    lines = []
    for index in range(start, len(history)):
        item = history[index]
        step_num = index + 1
        lines.append(f"[Observation {step_num}: '{item['observation']}', Action {step_num}: '{item['action']}']")
    return "\n".join(lines), len(lines)


def build_prompt(
    observation: str,
    info: Dict[str, Any],
    history: List[Dict[str, str]],
    history_length: int,
    experience: Optional[str] = None,
) -> str:
    action_template = format_prompt_list(list(info.get("action_templates", [])))
    available_objects = format_prompt_list(list(info.get("possible_objects", [])))
    task_description = str(info.get("task_description", ""))
    if not history or history_length <= 0:
        prompt = SCIENCEWORLD_TEMPLATE_NO_HIS.format(
            task_description=task_description,
            current_observation=observation,
            action_template=action_template,
            available_objects=available_objects,
        )
    else:
        history_text, valid_len = build_history(history, history_length)
        prompt = SCIENCEWORLD_TEMPLATE.format(
            task_description=task_description,
            step_count=len(history),
            history_length=valid_len,
            history_intro=f"Below are the most recent {valid_len} observation(s) and action(s)",
            action_history=history_text,
            current_step=len(history) + 1,
            current_observation=observation,
            action_template=action_template,
            available_objects=available_objects,
        )
        if len(prompt) > 13000:
            prompt = SCIENCEWORLD_TEMPLATE_NO_HIS.format(
                task_description=task_description,
                current_observation=observation,
                action_template=action_template,
                available_objects=available_objects,
            )
    if experience:
        prompt = f"{prompt}\n\n{EXPERIENCE_MARKER} {experience}"
    return prompt


def build_trajectory(detailed_steps: List[Dict[str, Any]]) -> str:
    lines = []
    for step in detailed_steps:
        lines.append(f"[STEP {step.get('step')}]")
        lines.append(f"Observation: {step.get('observation_before', '')}")
        lines.append(f"Action: {step.get('action', '')}")
        lines.append(f"Reward: {step.get('reward', 0.0)}")
        lines.append(f"Score: {step.get('task_score', 0.0)}")
        after = step.get("observation_after")
        if after:
            lines.append(f"Next observation: {after}")
        lines.append("")
    return "\n".join(lines).strip()


class ScienceWorldEpisode:
    def __init__(self, task: Dict[str, Any], config: Dict[str, Any]):
        self.task = _coerce_episode_kwargs(task, config.get("simplification_str", ""))
        self.config = config
        self.env = None

    def reset(self) -> Tuple[str, Dict[str, Any]]:
        env_cls = _load_scienceworld_env_cls(self.config.get("source_path"))
        jar_path = self.config.get("jar_path")
        resolved_jar = os.path.abspath(os.path.expanduser(jar_path)) if jar_path else None
        self.env = env_cls("", serverPath=resolved_jar, envStepLimit=self.config["max_steps"])
        self.env.load(
            self.task["task_name"],
            self.task["variation"],
            simplificationStr=self.task.get("simplification_str", self.config.get("simplification_str", "")),
            generateGoldPath=False,
        )
        observation, info = self.env.reset()
        return observation, self.augment_info(dict(info), done=False)

    def augment_info(self, info: Dict[str, Any], done: bool) -> Dict[str, Any]:
        score = float(info.get("score", 0.0))
        info.update(self.task)
        info["task_description"] = self.env.get_task_description() if self.env is not None else ""
        try:
            info["action_templates"] = list(self.env.get_possible_actions()) if self.env is not None else []
        except Exception:
            info["action_templates"] = []
        try:
            info["possible_objects"] = list(self.env.get_possible_objects()) if self.env is not None else []
        except Exception:
            info["possible_objects"] = []
        info["done"] = bool(done)
        info["won"] = bool(done and score >= 100.0)
        info["failed"] = bool(done and score < 100.0)
        return info

    def step(self, action: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        if self.env is None:
            raise RuntimeError("ScienceWorld environment was not reset")
        observation, reward, done, info = self.env.step(action)
        info = self.augment_info(dict(info), done=bool(done))
        return observation, float(reward), bool(done), info

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None


def make_child_branch(
    parent: Branch,
    rollback_step: int,
    experience: str,
    rollback_prompt: str,
    rollback_model_output: str,
    attempt_num: int,
) -> Branch:
    prefix_len = rollback_step - 1
    prefix_steps = [
        copy.deepcopy(step)
        for step in parent.detailed_steps
        if int(step.get("step", 0)) <= prefix_len
    ]
    return Branch(
        branch_id=f"{parent.branch_id}.{len(parent.children)}",
        attempt_num=attempt_num,
        depth=parent.depth + 1,
        parent_id=parent.branch_id,
        rollback_step=rollback_step,
        rollback_experience=experience,
        rollback_prompt=rollback_prompt,
        rollback_model_output=rollback_model_output,
        action_sequence=parent.action_sequence[:prefix_len],
        detailed_steps=prefix_steps,
    )


def request_rollback(
    branch: Branch,
    client: Any,
    config: Dict[str, Any],
    task_description: str,
    attempt_counter: Dict[str, int],
    failure: bool,
) -> Optional[Branch]:
    if branch.depth >= config["max_depth"] or branch.current_step <= 1:
        return None
    trajectory = build_trajectory(branch.detailed_steps)
    if failure:
        prompt = FAILURE_ROLLBACK_TEMPLATE.format(
            task_description=task_description,
            total_steps=branch.current_step,
            failure_reason=branch.failure_reason or "failed",
            task_score=branch.task_score,
            trajectory=trajectory,
        )
    else:
        prompt = PERIODIC_ROLLBACK_TEMPLATE.format(
            task_description=task_description,
            completed_steps=branch.current_step,
            total_steps=branch.current_step,
            trajectory=trajectory,
        )
    response = call_model(client, config["model"], prompt, config["temperature"], config["max_tokens"])
    rollback_step, experience = parse_rollback_response(response)
    if not rollback_step or not experience or not (1 <= rollback_step < branch.current_step):
        return None
    attempt_counter["count"] += 1
    child = make_child_branch(branch, rollback_step, experience, prompt, response, attempt_counter["count"])
    branch.children.append(child.branch_id)
    return child


def execute_branch(
    branch: Branch,
    task: Dict[str, Any],
    config: Dict[str, Any],
    attempt_counter: Dict[str, int],
) -> Tuple[Branch, List[Branch]]:
    OpenAI = maybe_import_openai()
    client = OpenAI(api_key=config["api_key"], base_url=config["base_url"])
    episode = ScienceWorldEpisode(task, config)
    children: List[Branch] = []
    branch.status = "running"
    branch.start_time = now_iso()

    try:
        observation, info = episode.reset()
        task_description = str(info.get("task_description", task.get("task_id", "")))
        branch.task_description = task_description
        history: List[Dict[str, str]] = []
        done = False
        total_reward = 0.0

        for step_num, action in enumerate(branch.action_sequence, start=1):
            obs_before = observation
            observation, reward, done, info = episode.step(action)
            total_reward += reward
            branch.task_score = float(info.get("score", branch.task_score))
            history.append({"observation": obs_before, "action": action})
            branch.current_step = step_num
            if not any(int(step.get("step", 0)) == step_num for step in branch.detailed_steps):
                branch.detailed_steps.append(
                    {
                        "step": step_num,
                        "observation_before": obs_before,
                        "prompt": None,
                        "model_output": None,
                        "action": action,
                        "reward": reward,
                        "task_score": branch.task_score,
                        "done": done,
                        "observation_after": observation,
                        "from_replay": True,
                    }
                )
            if done:
                break

        if branch.rollback_step is not None and not done:
            prompt = build_prompt(observation, info, history, config["history_length"], branch.rollback_experience)
            response = call_model(client, config["model"], prompt, config["temperature"], config["max_tokens"])
            action, valid = parse_action(response)
            obs_before = observation
            observation, reward, done, info = episode.step(action)
            total_reward += reward
            branch.task_score = float(info.get("score", branch.task_score))
            history.append({"observation": obs_before, "action": action})
            branch.action_sequence.append(action)
            branch.current_step = len(history)
            branch.detailed_steps.append(
                {
                    "step": branch.current_step,
                    "observation_before": obs_before,
                    "prompt": prompt,
                    "model_output": response,
                    "action": action,
                    "action_valid": valid,
                    "reward": reward,
                    "task_score": branch.task_score,
                    "done": done,
                    "observation_after": observation,
                    "info": make_jsonable(info),
                    "from_rollback": True,
                    "rollback_experience": branch.rollback_experience,
                }
            )

        reflected_steps: set[int] = set()
        while not done and branch.current_step < config["max_steps"]:
            if (
                branch.current_step > 0
                and branch.current_step % config["period"] == 0
                and branch.current_step not in reflected_steps
            ):
                reflected_steps.add(branch.current_step)
                child = request_rollback(branch, client, config, task_description, attempt_counter, failure=False)
                if child:
                    children.append(child)

            prompt = build_prompt(observation, info, history, config["history_length"])
            response = call_model(client, config["model"], prompt, config["temperature"], config["max_tokens"])
            action, valid = parse_action(response)
            obs_before = observation
            observation, reward, done, info = episode.step(action)
            total_reward += reward
            branch.task_score = float(info.get("score", branch.task_score))
            history.append({"observation": obs_before, "action": action})
            branch.action_sequence.append(action)
            branch.current_step = len(history)
            branch.detailed_steps.append(
                {
                    "step": branch.current_step,
                    "observation_before": obs_before,
                    "prompt": prompt,
                    "model_output": response,
                    "action": action,
                    "action_valid": valid,
                    "reward": reward,
                    "task_score": branch.task_score,
                    "done": done,
                    "observation_after": observation,
                    "info": make_jsonable(info),
                    "from_rollback": False,
                }
            )
            if done:
                branch.success = bool(info.get("won", False))
                break

        branch.total_reward = total_reward
        if branch.success:
            branch.status = "success"
        elif branch.status == "running":
            branch.status = "failed"
            branch.failure_reason = "environment_done_without_success" if done else "step_limit"

        if not branch.success:
            child = request_rollback(branch, client, config, task_description, attempt_counter, failure=True)
            if child:
                children.append(child)

    except Exception as exc:
        branch.status = "failed"
        branch.failure_reason = "exception"
        branch.error = str(exc)
        branch.detailed_steps.append({"error": str(exc), "traceback": traceback.format_exc()})
    finally:
        branch.end_time = now_iso()
        episode.close()

    return branch, children


def branch_to_json(branch: Branch) -> Dict[str, Any]:
    return {
        "attempt_num": branch.attempt_num,
        "branch_id": branch.branch_id,
        "depth": branch.depth,
        "parent_id": branch.parent_id,
        "rollback_step": branch.rollback_step,
        "rollback_experience": branch.rollback_experience,
        "rollback_prompt": branch.rollback_prompt,
        "rollback_model_output": branch.rollback_model_output,
        "status": branch.status,
        "current_step": branch.current_step,
        "total_reward": branch.total_reward,
        "task_score": branch.task_score,
        "success": branch.success,
        "task_description": branch.task_description,
        "action_sequence": branch.action_sequence,
        "detailed_steps": branch.detailed_steps,
        "children": branch.children,
        "start_time": branch.start_time,
        "end_time": branch.end_time,
        "failure_reason": branch.failure_reason,
        "error": branch.error,
    }


def execute_group(task: Dict[str, Any], sample_idx: int, group_idx: int, config: Dict[str, Any]) -> Dict[str, Any]:
    group_dir = Path(config["output_dir"]) / "samples" / f"sample_{sample_idx:04d}" / f"group_{group_idx:02d}"
    ensure_dir(group_dir)
    attempt_counter = {"count": 1}
    root = Branch("0", 1, 0, None, None, None)
    branches: Dict[str, Branch] = {"0": root}
    queue: Deque[str] = deque(["0"])
    successes: List[Branch] = []

    while queue:
        branch_id = queue.popleft()
        branch = branches[branch_id]
        updated, children = execute_branch(branch, task, config, attempt_counter)
        branches[branch_id] = updated
        dump_json(group_dir / f"attempt_{updated.attempt_num:03d}.json", branch_to_json(updated))
        if updated.success:
            successes.append(updated)
            if updated.attempt_num == 1 or len(successes) >= config["max_success_branches"]:
                break
        for child in children:
            branches[child.branch_id] = child
            queue.append(child.branch_id)
        if len(branches) >= config["max_branches"]:
            break

    summary = {
        "sample_idx": sample_idx,
        "group_idx": group_idx,
        "task": make_jsonable(task),
        "success": bool(successes),
        "success_count": len(successes),
        "success_attempt_nums": [branch.attempt_num for branch in successes],
        "first_try_success": any(branch.attempt_num == 1 for branch in successes),
        "total_attempts": len(branches),
        "timestamp": now_iso(),
    }
    dump_json(group_dir / "group_summary.json", summary)
    return summary


def collect(args: argparse.Namespace) -> Dict[str, Any]:
    tasks = load_task_specs(args.dataset, args.split, args.max_tasks, args.subset_seed, args.simplification_str)
    config = {
        "model": args.model,
        "base_url": args.base_url,
        "api_key": args.api_key or os.getenv("OPENAI_API_KEY", "EMPTY"),
        "temperature": args.temperature,
        "max_tokens": args.max_gen_tokens,
        "max_steps": args.max_steps,
        "history_length": args.history_length,
        "period": args.period,
        "num_groups": args.num_groups,
        "max_depth": args.max_depth,
        "max_branches": args.max_branches,
        "max_success_branches": args.max_success_branches,
        "source_path": args.source_path,
        "jar_path": args.jar_path,
        "simplification_str": args.simplification_str,
        "output_dir": args.output_dir,
    }
    ensure_dir(args.output_dir)
    jobs = [
        (task, sample_idx, group_idx)
        for group_idx in range(1, args.num_groups + 1)
        for sample_idx, task in enumerate(tasks)
    ]
    summaries: List[Dict[str, Any]] = []
    if args.workers <= 1:
        for task, sample_idx, group_idx in maybe_tqdm(jobs, "collect", len(jobs)):
            summaries.append(execute_group(task, sample_idx, group_idx, config))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(execute_group, task, sample_idx, group_idx, config) for task, sample_idx, group_idx in jobs]
            for future in maybe_tqdm(as_completed(futures), "collect", len(futures)):
                summaries.append(future.result())
    final_summary = {
        "timestamp": now_iso(),
        "config": make_jsonable(config),
        "num_tasks": len(tasks),
        "num_groups": args.num_groups,
        "successful_groups": sum(1 for item in summaries if item.get("success")),
        "group_summaries": summaries,
    }
    dump_json(Path(args.output_dir) / "summary.json", final_summary)
    return final_summary


def iter_attempt_files(sample_dir: Path) -> Iterable[Path]:
    for group_dir in sorted(sample_dir.glob("group_*")):
        yield from sorted(group_dir.glob("attempt_*.json"))


def step_response(step: Dict[str, Any]) -> str:
    return str(step.get("model_output") or step.get("response") or "")


def sample_steps(steps: List[Dict[str, Any]], sample_rate: float, rng: random.Random) -> List[Dict[str, Any]]:
    valid = [step for step in steps if step.get("prompt") and step_response(step)]
    if not valid:
        return []
    count = max(1, int(len(valid) * sample_rate))
    return rng.sample(valid, min(count, len(valid)))


def message_sample(prompt: str, response: str, source: str) -> Dict[str, Any]:
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ],
        "source": source,
    }


def sample_data(args: argparse.Namespace) -> List[Dict[str, Any]]:
    rng = random.Random(args.sample_seed)
    samples_root = Path(args.data_dir)
    if (samples_root / "samples").is_dir():
        samples_root = samples_root / "samples"
    rows: List[Dict[str, Any]] = []

    for sample_dir in sorted(path for path in samples_root.iterdir() if path.is_dir()):
        attempts = [load_json(path) for path in iter_attempt_files(sample_dir)]
        successes = [attempt for attempt in attempts if attempt.get("success")]
        if not successes:
            continue
        first_try = [attempt for attempt in successes if int(attempt.get("attempt_num", 0)) == 1]
        if first_try:
            chosen = rng.choice(first_try)
            for step in sample_steps(chosen.get("detailed_steps", []), args.sample_rate, rng):
                rows.append(message_sample(remove_experience_from_prompt(str(step["prompt"])), step_response(step), "rehearsal"))
            continue
        branch_successes = [attempt for attempt in successes if attempt.get("rollback_step") is not None]
        rng.shuffle(branch_successes)
        for attempt in branch_successes[: args.max_success_branches]:
            rollback_step = int(attempt["rollback_step"])
            detailed_steps = attempt.get("detailed_steps", [])
            cf_step = next(
                (
                    step
                    for step in detailed_steps
                    if int(step.get("step", 0)) == rollback_step and step.get("prompt") and step_response(step)
                ),
                None,
            )
            if cf_step:
                rows.append(
                    message_sample(
                        remove_experience_from_prompt(str(cf_step["prompt"])),
                        step_response(cf_step),
                        "counterfactual",
                    )
                )
            rehearsal_candidates = [
                step
                for step in detailed_steps
                if int(step.get("step", 0)) != rollback_step and not step.get("from_replay")
            ]
            for step in sample_steps(rehearsal_candidates, args.sample_rate, rng):
                rows.append(message_sample(remove_experience_from_prompt(str(step["prompt"])), step_response(step), "rehearsal"))

    if args.json_output:
        dump_json(args.json_output, rows)
    if args.output:
        try:
            from datasets import Dataset  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError("Please install datasets to write parquet output: pip install datasets") from exc
        ensure_dir(Path(args.output).parent)
        Dataset.from_list(rows).to_parquet(args.output)
    return rows


def add_collect_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", required=True, help="ScienceWorld dataset.json with train/test splits")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--subset-seed", type=int, default=0)
    parser.add_argument("--source-path", default=os.getenv("SCIENCEWORLD_SRC"))
    parser.add_argument("--jar-path", default=None)
    parser.add_argument("--simplification-str", default="easy")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-gen-tokens", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--history-length", type=int, default=DEFAULT_HISTORY_LENGTH)
    parser.add_argument("--period", type=int, default=DEFAULT_PERIOD)
    parser.add_argument("--num-groups", type=int, default=8)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--max-branches", type=int, default=100)
    parser.add_argument("--max-success-branches", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-dir", required=True)


def add_sample_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--json-output", default=None)
    parser.add_argument("--sample-rate", type=float, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument("--sample-seed", type=int, default=DEFAULT_SAMPLE_SEED)
    parser.add_argument("--max-success-branches", type=int, default=3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    collect_parser = subparsers.add_parser("collect")
    add_collect_args(collect_parser)
    sample_parser = subparsers.add_parser("sample")
    add_sample_args(sample_parser)
    pipeline_parser = subparsers.add_parser("pipeline")
    add_collect_args(pipeline_parser)
    add_sample_args(pipeline_parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "collect":
        collect(args)
    elif args.command == "sample":
        rows = sample_data(args)
        print(f"Collected {len(rows)} ScienceWorld SFT rows")
    elif args.command == "pipeline":
        collect(args)
        rows = sample_data(args)
        print(f"Collected {len(rows)} ScienceWorld SFT rows")


if __name__ == "__main__":
    main()

