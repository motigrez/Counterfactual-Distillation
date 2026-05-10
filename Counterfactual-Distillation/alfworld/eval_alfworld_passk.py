#!/usr/bin/env python3
"""ALFWorld pass@k evaluation for OpenAI-compatible chat models."""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
for path in (SCRIPT_DIR, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from collect_alfworld_rollback_and_data import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_HISTORY_LENGTH,
    DEFAULT_MAX_STEPS,
    AlfworldEpisode,
    build_prompt,
    dump_json,
    extract_task_description,
    list_game_files,
    make_jsonable,
    make_task,
    maybe_import_openai,
    maybe_tqdm,
    parse_action,
)


@dataclass
class RolloutResult:
    sample_idx: int
    attempt_idx: int
    task_id: str
    success: bool
    steps: int
    episode_reward: float
    skipped: bool = False
    task_description: Optional[str] = None
    steps_detail: List[dict] = field(default_factory=list)


def now_iso() -> str:
    return datetime.now().isoformat()


def run_rollout(
    task: Dict[str, Any],
    sample_idx: int,
    attempt_idx: int,
    client: Any,
    model: str,
    max_steps: int,
    history_length: int,
    temperature: float,
    max_tokens: int,
) -> RolloutResult:
    episode = AlfworldEpisode(task["game_file"], max_steps)
    history: List[Dict[str, str]] = []
    steps_detail: List[dict] = []
    total_reward = 0.0
    success = False
    task_description = None
    try:
        observation, info = episode.reset()
        task_description = extract_task_description(observation)
        done = False
        while not done and len(history) < max_steps:
            prompt = build_prompt(
                observation=observation,
                admissible_actions=list(info.get("admissible_commands", [])),
                task_description=task_description,
                history=history,
                history_length=history_length,
            )
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                ).choices[0].message.content or ""
            except Exception:
                response = ""

            action, valid = parse_action(response)
            obs_before = observation
            if not action:
                reward = 0.0
                done = True
                info = dict(info)
                info["failure_reason"] = "no_action_from_model"
            else:
                observation, reward, done, info = episode.step(action)
            total_reward += float(reward)
            history.append({"observation": obs_before, "action": action})
            step_num = len(history)
            steps_detail.append(
                {
                    "step": step_num,
                    "observation_before": obs_before,
                    "prompt": prompt,
                    "model_output": response,
                    "action": action,
                    "action_valid": valid,
                    "reward": float(reward),
                    "done": bool(done),
                    "observation_after": observation,
                    "info": make_jsonable(info),
                }
            )
            if done:
                success = bool(info.get("won", False))
                break
    except Exception as exc:
        steps_detail.append({"error": str(exc)})
    finally:
        episode.close()

    return RolloutResult(
        sample_idx=sample_idx,
        attempt_idx=attempt_idx,
        task_id=str(task["task_id"]),
        success=success,
        steps=len(history),
        episode_reward=total_reward,
        task_description=task_description,
        steps_detail=steps_detail,
    )


def save_attempt(output_dir: str, result: RolloutResult) -> None:
    sample_dir = Path(output_dir) / "samples" / f"sample_{result.sample_idx:04d}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    dump_json(sample_dir / f"attempt_{result.attempt_idx:03d}.json", result.__dict__)


def run_evaluation(
    tasks: List[Dict[str, Any]],
    mode: str,
    k: int,
    base_url: str,
    api_key: str,
    model: str,
    max_steps: int,
    history_length: int,
    temperature: float,
    max_tokens: int,
    workers: int,
    output_dir: Optional[str],
) -> List[RolloutResult]:
    OpenAI = maybe_import_openai()
    task_queue: "queue.Queue[Tuple[int, int, Dict[str, Any]]]" = queue.Queue()
    for attempt_idx in range(k):
        for sample_idx, task in enumerate(tasks):
            task_queue.put((attempt_idx, sample_idx, task))

    results: List[RolloutResult] = []
    results_lock = threading.Lock()
    solved: Set[int] = set()
    solved_lock = threading.Lock()
    thread_local = threading.local()

    def get_client() -> Any:
        client = getattr(thread_local, "client", None)
        if client is None:
            client = OpenAI(api_key=api_key, base_url=base_url)
            thread_local.client = client
        return client

    def worker() -> None:
        while True:
            try:
                attempt_idx, sample_idx, task = task_queue.get_nowait()
            except queue.Empty:
                break
            try:
                if mode == "retry":
                    with solved_lock:
                        if sample_idx in solved:
                            result = RolloutResult(
                                sample_idx=sample_idx,
                                attempt_idx=attempt_idx,
                                task_id=str(task["task_id"]),
                                success=True,
                                steps=0,
                                episode_reward=0.0,
                                skipped=True,
                            )
                            with results_lock:
                                results.append(result)
                            if output_dir:
                                save_attempt(output_dir, result)
                            continue

                result = run_rollout(
                    task=task,
                    sample_idx=sample_idx,
                    attempt_idx=attempt_idx,
                    client=get_client(),
                    model=model,
                    max_steps=max_steps,
                    history_length=history_length,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                if mode == "retry" and result.success:
                    with solved_lock:
                        solved.add(sample_idx)
                with results_lock:
                    results.append(result)
                if output_dir:
                    save_attempt(output_dir, result)
            finally:
                task_queue.task_done()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in maybe_tqdm(threads, "eval", len(threads)):
        thread.join()
    return results


def compute_metrics(results: List[RolloutResult], mode: str, n: int, k: int) -> Dict[str, Any]:
    if mode == "avg":
        per_attempt = []
        for attempt_idx in range(k):
            values = [result.success for result in results if result.attempt_idx == attempt_idx]
            per_attempt.append(sum(values) / len(values) if values else 0.0)
        return {
            "metric": "avg_pass_at_1",
            "n": n,
            "k": k,
            "per_attempt_success_rate": per_attempt,
            "avg_success_rate": sum(per_attempt) / len(per_attempt) if per_attempt else 0.0,
        }

    solved = set()
    curve = []
    for attempt_idx in range(k):
        for result in results:
            if result.attempt_idx == attempt_idx and result.success:
                solved.add(result.sample_idx)
        curve.append(len(solved) / n if n else 0.0)
    return {
        "metric": "retry_pass_at_k",
        "n": n,
        "k": k,
        "pass_at_k": len(solved) / n if n else 0.0,
        "cumulative_success_rate": curve,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alfworld-config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--split", default="eval_in_distribution", choices=["train", "eval_in_distribution", "eval_out_of_distribution"])
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--subset-seed", type=int, default=0)
    parser.add_argument("--mode", choices=["avg", "retry"], default="avg")
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--history-length", type=int, default=DEFAULT_HISTORY_LENGTH)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-gen-tokens", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    game_files = list_game_files(args.alfworld_config, args.split, args.max_tasks, args.subset_seed)
    tasks = [make_task(game_file) for game_file in game_files]
    results = run_evaluation(
        tasks=tasks,
        mode=args.mode,
        k=args.k,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        max_steps=args.max_steps,
        history_length=args.history_length,
        temperature=args.temperature,
        max_tokens=args.max_gen_tokens,
        workers=args.workers,
        output_dir=args.output_dir,
    )
    metrics = compute_metrics(results, args.mode, len(tasks), args.k)
    summary = {
        "timestamp": now_iso(),
        "metrics": metrics,
        "config": vars(args),
        "results": [
            {
                "sample_idx": result.sample_idx,
                "attempt_idx": result.attempt_idx,
                "task_id": result.task_id,
                "success": result.success,
                "steps": result.steps,
                "episode_reward": result.episode_reward,
                "skipped": result.skipped,
            }
            for result in results
        ],
    }
    print(json.dumps(metrics, indent=2))
    if args.output_dir:
        dump_json(Path(args.output_dir) / "summary.json", summary)


if __name__ == "__main__":
    main()

