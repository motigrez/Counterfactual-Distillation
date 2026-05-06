#!/usr/bin/env python3
"""
WebShop pass@k evaluation script.

The prompt construction mirrors WebshopEnvironmentManager:
  - task text is extracted from the raw WebShop reset observation
  - observations are reformatted after the task segment
  - available actions are rendered as search[...] / click[...]
  - the most recent history_length observation/action pairs are included

The default split file follows the active repository wrapper in
agent_system/environments/env_package/webshop/envs.py:
  - test: range(500), all 500 ids are used by default
  - train: range(500, len(goals)), from which rollback training uses 5000 ids
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import random
import re
import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_system.environments.prompts.webshop import (  # noqa: E402
    WEBSHOP_TEMPLATE,
    WEBSHOP_TEMPLATE_NO_HIS,
)

try:
    from openai import OpenAI  # ty: ignore[unresolved-import]
except ImportError as exc:
    raise ImportError("Please install the openai package first: pip install openai") from exc


DEFAULT_SPLIT_FILE = Path(__file__).with_name("webshop_splits.json")
DEFAULT_TRAIN_POOL_SIZE = 5000
DEFAULT_TEST_SIZE = 500
DEFAULT_RUNTIME_TEST_SIZE = None
REPO_TEST_START = 0
REPO_TRAIN_START = 500

DEFAULT_MAX_STEPS = 15
DEFAULT_HISTORY_LENGTH = 2
DEFAULT_DATA_SIZE = "small"

_ACTION_RE = re.compile(r"<\s*action\s*>(.*?)<\s*/\s*action\s*>", re.IGNORECASE | re.DOTALL)
_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")
_WEB_ENV_CLASS: Any = None


@dataclass
class RolloutResult:
    sample_idx: int
    attempt_idx: int
    goal_idx: int
    success: bool
    steps: int
    episode_reward: float
    task_score: float
    skipped: bool = False
    task_description: Optional[str] = None
    steps_detail: List[dict] = field(default_factory=list)


@dataclass
class ThreadRuntime:
    env: Any
    client: OpenAI


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def now_iso() -> str:
    return datetime.now().isoformat()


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


def dump_json(path: str | Path, obj: Any) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def build_default_split(
    train_pool_size: int = DEFAULT_TRAIN_POOL_SIZE,
    test_size: int = DEFAULT_TEST_SIZE,
) -> Dict[str, Any]:
    return {
        "metadata": {
            "created_at": now_iso(),
            "repository_split_logic": {
                "test": "range(500)",
                "train": "range(500, len(goals))",
                "source": "agent_system/environments/env_package/webshop/envs.py",
            },
            "rollback_train_pool_size": train_pool_size,
            "test_size": test_size,
            "note": (
                "Entries are WebShop goal/session indices. The environment's "
                "goal order is determined by the WebAgentTextEnv seed."
            ),
        },
        "rollback_train": list(range(REPO_TRAIN_START, REPO_TRAIN_START + train_pool_size)),
        "test": list(range(REPO_TEST_START, REPO_TEST_START + test_size)),
    }


def load_or_create_split_file(
    split_file: str,
    train_pool_size: int,
    test_size: int,
) -> Dict[str, Any]:
    path = Path(split_file)
    if not path.exists():
        data = build_default_split(train_pool_size=train_pool_size, test_size=test_size)
        dump_json(path, data)
        return data
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    expected_test = list(range(REPO_TEST_START, REPO_TEST_START + test_size))
    current_test = data.get("test")
    if (
        isinstance(current_test, list)
        and len(current_test) < test_size
        and current_test == expected_test[: len(current_test)]
    ):
        data["test"] = expected_test
        metadata = data.setdefault("metadata", {})
        metadata["test_size"] = test_size
        metadata["updated_at"] = now_iso()
        dump_json(path, data)

    return data


def normalize_split_name(split: str) -> str:
    return "rollback_train" if split == "train" else split


def load_goal_indices(
    split_file: str,
    split: str,
    train_pool_size: int,
    test_size: int,
) -> List[int]:
    split_data = load_or_create_split_file(
        split_file=split_file,
        train_pool_size=train_pool_size,
        test_size=test_size,
    )
    split_key = normalize_split_name(split)
    if split_key not in split_data:
        raise KeyError(f"Split file {split_file} does not contain key {split_key!r}")

    entries = split_data[split_key]
    goal_indices: List[int] = []
    for entry in entries:
        if isinstance(entry, dict):
            goal_indices.append(int(entry.get("goal_idx", entry.get("session", entry.get("index")))))
        else:
            goal_indices.append(int(entry))
    return goal_indices


def resolve_webshop_paths(data_size: str) -> Tuple[str, str]:
    data_dir = ROOT / "agent_system" / "environments" / "env_package" / "webshop" / "webshop" / "data"
    if data_size == "small":
        return str(data_dir / "items_shuffle_1000.json"), str(data_dir / "items_ins_v2_1000.json")
    if data_size == "full":
        return str(data_dir / "items_shuffle.json"), str(data_dir / "items_ins_v2.json")
    raise ValueError(f"Unsupported data_size: {data_size}")


def import_webshop_env() -> Any:
    global _WEB_ENV_CLASS
    if _WEB_ENV_CLASS is None:
        webshop_root = ROOT / "agent_system" / "environments" / "env_package" / "webshop" / "webshop"
        if str(webshop_root) not in sys.path:
            sys.path.insert(0, str(webshop_root))
        from web_agent_site.envs import WebAgentTextEnv  # noqa: WPS433

        _WEB_ENV_CLASS = WebAgentTextEnv
    return _WEB_ENV_CLASS


def create_webshop_env(env_seed: int, data_size: str, human_goals: bool) -> Any:
    WebAgentTextEnv = import_webshop_env()
    file_path, attr_path = resolve_webshop_paths(data_size)
    return WebAgentTextEnv(
        observation_mode="text",
        file_path=file_path,
        attr_path=attr_path,
        num_products=None,
        human_goals=human_goals,
        seed=env_seed,
    )


def extract_task(raw_obs: str) -> str:
    parts = raw_obs.split(" [SEP] ")
    if len(parts) >= 3 and parts[1] == "Instruction:":
        return parts[2]
    marker = "Instruction:"
    if marker in raw_obs:
        return raw_obs.split(marker, 1)[1].split(" [SEP] ", 1)[0].strip()
    raise ValueError(f"Task description not found in WebShop observation: {raw_obs[:200]}")


def format_obs(raw_obs: str, task: str) -> str:
    parts = raw_obs.split(" [SEP] ")
    try:
        index = parts.index(task)
        return " [SEP] ".join(f"'{part}'" for part in parts[index + 1 :])
    except ValueError:
        return raw_obs


def format_available_actions(avail: Dict[str, Any]) -> List[str]:
    actions: List[str] = []
    for key in avail.keys():
        if key not in ["has_search_bar", "clickables"]:
            raise ValueError(f"Unknown key in available actions: {key}")

    if avail.get("has_search_bar"):
        actions.append("search[<your query>]")

    for text in avail.get("clickables", []):
        actions.append(f"click[{text}]")

    return actions


def action_list_for_prompt(avail: Dict[str, Any]) -> str:
    return "\n".join(f"'{action}'," for action in format_available_actions(avail))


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


def build_prompt(
    task_description: str,
    current_obs: str,
    available_actions: Dict[str, Any],
    history_obs: List[str],
    history_act: List[str],
    current_step: int,
    history_length: int,
) -> str:
    actions_text = action_list_for_prompt(available_actions)
    if current_step == 0 or history_length <= 0 or not history_act:
        return WEBSHOP_TEMPLATE_NO_HIS.format(
            task_description=task_description,
            current_observation=current_obs,
            available_actions=actions_text,
        )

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
    return prompt


def parse_action(response: str) -> Tuple[str, bool]:
    lowered = response.lower()
    match = _ACTION_RE.search(lowered)
    if not match:
        return lowered[-20:], False

    action = match.group(1).strip().lower()
    has_think = "<think>" in response and "</think>" in response
    valid = bool(has_think and not _CHINESE_RE.search(response))
    return action, valid


def reset_webshop(env: Any, goal_idx: int) -> Tuple[str, str, Dict[str, Any]]:
    goals_len = len(env.server.goals)
    if goal_idx < 0 or goal_idx >= goals_len:
        raise IndexError(
            f"goal_idx={goal_idx} is outside this WebShop goal list of length {goals_len}. "
            "Use --data-size full or regenerate a smaller split if needed."
        )

    raw_obs, info = env.reset(session=goal_idx)
    task = extract_task(raw_obs)
    info = dict(info or {})
    info["available_actions"] = env.get_available_actions()
    info["won"] = False
    info["task_score"] = 0.0
    info["task_description"] = task
    return format_obs(raw_obs, task), task, info


def step_webshop(env: Any, action: str, task: str) -> Tuple[str, float, bool, Dict[str, Any]]:
    raw_obs, raw_reward, done, info = env.step(action)
    info = dict(info or {})
    info["available_actions"] = env.get_available_actions()
    info["task_score"] = float(raw_reward)
    info["won"] = bool(done and raw_reward == 1.0)
    reward = 10.0 if info["won"] else 0.0
    return format_obs(raw_obs, task), reward, bool(done), info


def run_rollout(
    runtime: ThreadRuntime,
    sample_idx: int,
    attempt_idx: int,
    goal_idx: int,
    model: str,
    max_steps: int,
    history_length: int,
    temperature: float,
    max_tokens: int,
) -> RolloutResult:
    obs_text, task, info = reset_webshop(runtime.env, goal_idx)
    history_obs: List[str] = []
    history_act: List[str] = []
    episode_reward = 0.0
    task_score = 0.0
    steps_detail: List[dict] = []
    step = 0

    while step < max_steps:
        obs_before = obs_text
        available_before = make_jsonable(info.get("available_actions", {}))
        prompt = build_prompt(
            task_description=task,
            current_obs=obs_before,
            available_actions=info["available_actions"],
            history_obs=history_obs,
            history_act=history_act,
            current_step=step,
            history_length=history_length,
        )

        try:
            resp = runtime.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            response_text = resp.choices[0].message.content or ""
        except Exception:
            response_text = ""

        action_text, action_valid = parse_action(response_text)

        history_obs.append(obs_before)
        history_act.append(action_text)

        obs_text, reward, done, info = step_webshop(runtime.env, action_text, task)
        episode_reward += float(reward)
        task_score = float(info.get("task_score", task_score))
        step += 1

        steps_detail.append(
            {
                "step": step,
                "obs_before": obs_before,
                "prompt": prompt,
                "response": response_text,
                "action_valid": action_valid,
                "action_text": action_text,
                "available_actions_before": available_before,
                "obs_after": obs_text,
                "reward": float(reward),
                "task_score": task_score,
                "done": bool(done),
                "info": make_jsonable(info),
            }
        )

        if done:
            break

    return RolloutResult(
        sample_idx=sample_idx,
        attempt_idx=attempt_idx,
        goal_idx=goal_idx,
        success=bool(info.get("won", False)),
        steps=step,
        episode_reward=episode_reward,
        task_score=task_score,
        task_description=task,
        steps_detail=steps_detail,
    )


def _save_attempt_file(output_dir: str, result: RolloutResult) -> None:
    sample_dir = os.path.join(output_dir, "samples", f"sample_{result.sample_idx:04d}")
    ensure_dir(sample_dir)
    attempt_path = os.path.join(sample_dir, f"attempt_{result.attempt_idx:03d}.json")
    dump_json(
        attempt_path,
        {
            "sample_idx": result.sample_idx,
            "attempt_idx": result.attempt_idx,
            "goal_idx": result.goal_idx,
            "success": result.success,
            "total_steps": result.steps,
            "episode_reward": result.episode_reward,
            "task_score": result.task_score,
            "skipped": result.skipped,
            "task_description": result.task_description,
            "steps_detail": result.steps_detail,
        },
    )


def run_evaluation(
    goal_indices: List[int],
    mode: str,
    k: int,
    base_url: str,
    api_key: str,
    model: str,
    max_steps: int,
    history_length: int,
    temperature: float,
    max_tokens: int,
    n_workers: int,
    env_seed: int,
    data_size: str,
    human_goals: bool,
    output_dir: Optional[str] = None,
) -> List[RolloutResult]:
    n = len(goal_indices)
    task_queue: "queue.Queue[Tuple[int, int, int]]" = queue.Queue()
    for attempt_j in range(k):
        for sample_i, goal_idx in enumerate(goal_indices):
            task_queue.put((attempt_j, sample_i, goal_idx))

    results: List[RolloutResult] = []
    results_lock = threading.Lock()
    solved_set: Set[int] = set()
    solved_lock = threading.Lock()
    stat_lock = threading.Lock()
    stat_solved = [0]
    stat_done = [0]
    thread_local = threading.local()

    def get_runtime() -> ThreadRuntime:
        runtime = getattr(thread_local, "runtime", None)
        if runtime is None:
            runtime = ThreadRuntime(
                env=create_webshop_env(env_seed=env_seed, data_size=data_size, human_goals=human_goals),
                client=OpenAI(base_url=base_url, api_key=api_key),
            )
            thread_local.runtime = runtime
        return runtime

    pbar = tqdm(total=task_queue.qsize(), desc=f"[{mode}] k={k}, n={n}")
    pbar_lock = threading.Lock()

    def worker() -> None:
        while True:
            try:
                attempt_j, sample_i, goal_idx = task_queue.get_nowait()
            except queue.Empty:
                break

            try:
                if mode == "retry":
                    with solved_lock:
                        already_solved = sample_i in solved_set
                    if already_solved:
                        result = RolloutResult(
                            sample_idx=sample_i,
                            attempt_idx=attempt_j,
                            goal_idx=goal_idx,
                            success=True,
                            steps=0,
                            episode_reward=0.0,
                            task_score=1.0,
                            skipped=True,
                        )
                        with results_lock:
                            results.append(result)
                        if output_dir:
                            _save_attempt_file(output_dir, result)
                        continue

                result = run_rollout(
                    runtime=get_runtime(),
                    sample_idx=sample_i,
                    attempt_idx=attempt_j,
                    goal_idx=goal_idx,
                    model=model,
                    max_steps=max_steps,
                    history_length=history_length,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

                if mode == "retry" and result.success:
                    with solved_lock:
                        solved_set.add(sample_i)

                with stat_lock:
                    stat_done[0] += 1
                    if mode == "retry":
                        with solved_lock:
                            stat_solved[0] = len(solved_set)
                    elif result.success:
                        stat_solved[0] += 1

                with results_lock:
                    results.append(result)
                if output_dir:
                    _save_attempt_file(output_dir, result)

            except Exception as exc:
                result = RolloutResult(
                    sample_idx=sample_i,
                    attempt_idx=attempt_j,
                    goal_idx=goal_idx,
                    success=False,
                    steps=0,
                    episode_reward=0.0,
                    task_score=0.0,
                    steps_detail=[{"error": str(exc)}],
                )
                with results_lock:
                    results.append(result)
                if output_dir:
                    _save_attempt_file(output_dir, result)
                with stat_lock:
                    stat_done[0] += 1
                tqdm.write(f"[ERROR] sample={sample_i} goal_idx={goal_idx} attempt={attempt_j}: {exc}")

            finally:
                with pbar_lock:
                    pbar.update(1)
                    with stat_lock:
                        solved = stat_solved[0]
                        done_count = stat_done[0]
                    if mode == "retry":
                        pbar.set_postfix(solved=f"{solved}/{n}")
                    else:
                        rate = solved / done_count if done_count else 0.0
                        pbar.set_postfix(success=f"{solved}/{done_count}", sr=f"{rate:.3f}")
                task_queue.task_done()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(n_workers)]
    for thread in threads:
        thread.start()
    task_queue.join()
    pbar.close()
    return results


def compute_metrics_avg(results: List[RolloutResult], n: int, k: int) -> Dict[str, Any]:
    table: Dict[int, Dict[int, bool]] = {}
    for result in results:
        table.setdefault(result.attempt_idx, {})[result.sample_idx] = result.success

    per_attempt_sr: List[float] = []
    for attempt_idx in range(k):
        values = list(table.get(attempt_idx, {}).values())
        if values:
            per_attempt_sr.append(sum(1 for value in values if value) / len(values))

    return {
        "mode": "avg",
        "metric": "pass@1 (mean over k runs)",
        "k": k,
        "n_samples": n,
        "per_attempt_success_rate": per_attempt_sr,
        "avg_success_rate": sum(per_attempt_sr) / len(per_attempt_sr) if per_attempt_sr else 0.0,
    }


def compute_metrics_retry(results: List[RolloutResult], n: int, k: int) -> Dict[str, Any]:
    ever_solved: Dict[int, bool] = {idx: False for idx in range(n)}
    newly_solved_per_attempt: Dict[int, Set[int]] = {idx: set() for idx in range(k)}

    for result in results:
        if result.success:
            ever_solved[result.sample_idx] = True
            if not result.skipped:
                newly_solved_per_attempt[result.attempt_idx].add(result.sample_idx)

    solved_so_far: Set[int] = set()
    cumulative_sr: List[float] = []
    for attempt_idx in range(k):
        solved_so_far |= newly_solved_per_attempt[attempt_idx]
        cumulative_sr.append(len(solved_so_far) / n if n else 0.0)

    solved_count = sum(1 for value in ever_solved.values() if value)
    return {
        "mode": "retry",
        "metric": f"pass@{k}",
        "k": k,
        "n_samples": n,
        "passk": solved_count / n if n else 0.0,
        "solved_count": solved_count,
        "cumulative_success_rate_per_attempt": cumulative_sr,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WebShop pass@k evaluation")
    parser.add_argument("--split-file", default=str(DEFAULT_SPLIT_FILE))
    parser.add_argument("--split", default="test", choices=["test", "rollback_train", "train"])
    parser.add_argument("--train-pool-size", type=int, default=DEFAULT_TRAIN_POOL_SIZE)
    parser.add_argument("--test-size", type=int, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--max-samples", type=int, default=DEFAULT_RUNTIME_TEST_SIZE)

    parser.add_argument("--mode", required=True, choices=["avg", "retry"])
    parser.add_argument("--k", type=int, default=4)

    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True)

    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--history-length", type=int, default=DEFAULT_HISTORY_LENGTH)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=512)

    parser.add_argument("--env-seed", type=int, default=1000)
    parser.add_argument("--data-size", choices=["small", "full"], default=DEFAULT_DATA_SIZE)
    parser.add_argument("--human-goals", action="store_true")

    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    goal_indices = load_goal_indices(
        split_file=args.split_file,
        split=args.split,
        train_pool_size=args.train_pool_size,
        test_size=args.test_size,
    )
    if args.max_samples is not None:
        goal_indices = goal_indices[: args.max_samples]

    print("WebShop evaluation config:")
    print(f"  model          : {args.model}")
    print(f"  base_url       : {args.base_url}")
    print(f"  split_file     : {args.split_file}")
    print(f"  split          : {args.split} ({len(goal_indices)} samples)")
    print(f"  goal_idx range : {goal_indices[:3]} ... {goal_indices[-3:] if goal_indices else []}")
    print(f"  mode           : {args.mode}")
    print(f"  k              : {args.k}")
    print(f"  workers        : {args.workers}")
    print(f"  max_steps      : {args.max_steps}")
    print(f"  history_length : {args.history_length}")
    print(f"  data_size      : {args.data_size}")
    print(f"  env_seed       : {args.env_seed}")
    print()

    output_dir = args.output_dir
    if output_dir:
        ensure_dir(os.path.join(output_dir, "samples"))

    results = run_evaluation(
        goal_indices=goal_indices,
        mode=args.mode,
        k=args.k,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        max_steps=args.max_steps,
        history_length=args.history_length,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        n_workers=args.workers,
        env_seed=args.env_seed,
        data_size=args.data_size,
        human_goals=args.human_goals,
        output_dir=output_dir,
    )

    metrics = (
        compute_metrics_avg(results, len(goal_indices), args.k)
        if args.mode == "avg"
        else compute_metrics_retry(results, len(goal_indices), args.k)
    )

    print("\n" + "=" * 60)
    print(f"  metric         : {metrics['metric']}")
    if args.mode == "avg":
        sr_str = "  ".join(
            f"attempt{idx}: {sr:.4f}" for idx, sr in enumerate(metrics["per_attempt_success_rate"])
        )
        print(f"  per attempt    : {sr_str}")
        print(f"  avg_success    : {metrics['avg_success_rate']:.4f}")
    else:
        cumsr = "  ".join(
            f"@{idx + 1}: {sr:.4f}"
            for idx, sr in enumerate(metrics["cumulative_success_rate_per_attempt"])
        )
        print(f"  cumulative     : {cumsr}")
        print(f"  pass@{args.k:<9}: {metrics['passk']:.4f} ({metrics['solved_count']}/{len(goal_indices)})")
    print("=" * 60)

    if output_dir:
        rollout_summaries = [
            {
                "sample_idx": result.sample_idx,
                "attempt_idx": result.attempt_idx,
                "goal_idx": result.goal_idx,
                "success": result.success,
                "total_steps": result.steps,
                "episode_reward": result.episode_reward,
                "task_score": result.task_score,
                "skipped": result.skipped,
                "task_description": result.task_description,
            }
            for result in results
        ]
        summary_path = os.path.join(output_dir, "summary.json")
        dump_json(
            summary_path,
            {
                "config": vars(args),
                "goal_indices": goal_indices,
                "metrics": metrics,
                "rollouts": rollout_summaries,
            },
        )
        print(f"\nsummary.json saved: {summary_path}")
        print(f"sample details    : {os.path.join(output_dir, 'samples')}")


if __name__ == "__main__":
    main()
