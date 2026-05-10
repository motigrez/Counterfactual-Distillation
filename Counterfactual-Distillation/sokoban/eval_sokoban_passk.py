#!/usr/bin/env python3
"""Sokoban pass@k evaluation with fixed seeds."""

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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_system.environments.env_package.sokoban.sokoban.env import SokobanEnv  # noqa: E402
from agent_system.environments.prompts.sokoban import (  # noqa: E402
    SOKOBAN_TEMPLATE,
    SOKOBAN_TEMPLATE_NO_HIS,
)

try:
    from openai import OpenAI  # type: ignore[import-untyped]
except ImportError as exc:
    raise ImportError("Please install the openai package first: pip install openai") from exc

try:
    from tqdm import tqdm  # type: ignore[import-untyped]
except Exception:  # pragma: no cover
    tqdm = None


ACTION_TEXT_TO_INT = {"up": 1, "down": 2, "left": 3, "right": 4}
ACTION_INT_TO_TEXT = {0: "Still", 1: "Up", 2: "Down", 3: "Left", 4: "Right"}


@dataclass
class RolloutResult:
    sample_idx: int
    attempt_idx: int
    seed: int
    success: bool
    steps: int
    episode_reward: float
    skipped: bool = False
    steps_detail: List[dict] = field(default_factory=list)


def now_iso() -> str:
    return datetime.now().isoformat()


def parse_action(response: str) -> Tuple[int, bool]:
    text = (response or "").lower()
    start = text.find("<action>")
    end = text.find("</action>")
    has_think = "<think>" in text and "</think>" in text
    if start == -1 or end == -1 or not has_think:
        return 0, False
    extracted = text[start + len("<action>"):end].strip()
    for name, value in ACTION_TEXT_TO_INT.items():
        if name in extracted:
            return value, True
    return 0, False


def build_prompt(
    current_obs: str,
    history_length: int,
    recent_obs: List[str],
    recent_act: List[str],
    current_step: int,
) -> str:
    if current_step == 0 or history_length <= 0 or not recent_act:
        return SOKOBAN_TEMPLATE_NO_HIS.format(current_observation=current_obs)

    valid_len = min(len(recent_act), history_length)
    obs_window = recent_obs[-valid_len:]
    act_window = recent_act[-valid_len:]
    history = "".join(
        f"\nStep {idx + 1}:\nObservation:\n{obs}\nAction: {act}"
        for idx, (obs, act) in enumerate(zip(obs_window, act_window))
    )
    return SOKOBAN_TEMPLATE.format(
        step_count=current_step,
        history_length=valid_len,
        action_history=history,
        current_step=current_step + 1,
        current_observation=current_obs,
    )


def run_rollout(
    sample_idx: int,
    attempt_idx: int,
    seed: int,
    client: OpenAI,
    model: str,
    max_steps: int,
    history_length: int,
    dim_room: Tuple[int, int],
    num_boxes: int,
    search_depth: int,
    temperature: float,
    max_tokens: int,
) -> RolloutResult:
    env = SokobanEnv(
        mode="tiny_rgb_array",
        dim_room=dim_room,
        max_steps=max_steps,
        num_boxes=num_boxes,
        search_depth=search_depth,
    )
    obs_text, _ = env.reset(seed=seed)
    recent_obs: List[str] = []
    recent_act: List[str] = []
    episode_reward = 0.0
    steps_detail: List[dict] = []
    info: Dict[str, Any] = {}

    for step in range(max_steps):
        prompt = build_prompt(obs_text, history_length, recent_obs, recent_act, step)
        obs_before = obs_text
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            ).choices[0].message.content or ""
        except Exception:
            response = ""

        action_int, action_valid = parse_action(response)
        recent_obs.append(obs_text)
        recent_act.append(ACTION_INT_TO_TEXT[action_int])
        if len(recent_obs) > history_length + 1:
            recent_obs.pop(0)
            recent_act.pop(0)

        obs_text, reward, done, info = env.step(action_int)
        episode_reward += float(reward)
        steps_detail.append(
            {
                "step": step + 1,
                "obs_before": obs_before,
                "prompt": prompt,
                "response": response,
                "action_valid": action_valid,
                "action_int": action_int,
                "action_text": ACTION_INT_TO_TEXT[action_int],
                "obs_after": obs_text,
                "reward": float(reward),
                "done": bool(done),
                "info": {str(k): v for k, v in info.items()},
            }
        )
        if done:
            break

    return RolloutResult(
        sample_idx=sample_idx,
        attempt_idx=attempt_idx,
        seed=seed,
        success=bool(info.get("won", False)),
        steps=len(steps_detail),
        episode_reward=episode_reward,
        steps_detail=steps_detail,
    )


def save_attempt(output_dir: str, result: RolloutResult) -> None:
    sample_dir = Path(output_dir) / "samples" / f"sample_{result.sample_idx:04d}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    with (sample_dir / f"attempt_{result.attempt_idx:03d}.json").open("w", encoding="utf-8") as f:
        json.dump(result.__dict__, f, ensure_ascii=False, indent=2)


def run_evaluation(
    seeds: List[int],
    mode: str,
    k: int,
    base_url: str,
    api_key: str,
    model: str,
    max_steps: int,
    history_length: int,
    dim_room: Tuple[int, int],
    num_boxes: int,
    search_depth: int,
    temperature: float,
    max_tokens: int,
    workers: int,
    output_dir: Optional[str],
) -> List[RolloutResult]:
    task_queue: "queue.Queue[Tuple[int, int, int]]" = queue.Queue()
    for attempt_idx in range(k):
        for sample_idx, seed in enumerate(seeds):
            task_queue.put((attempt_idx, sample_idx, seed))

    results: List[RolloutResult] = []
    results_lock = threading.Lock()
    solved: Set[int] = set()
    solved_lock = threading.Lock()
    thread_local = threading.local()

    def get_client() -> OpenAI:
        client = getattr(thread_local, "client", None)
        if client is None:
            client = OpenAI(base_url=base_url, api_key=api_key)
            thread_local.client = client
        return client

    progress = tqdm(total=task_queue.qsize(), desc=f"[{mode}] k={k}, n={len(seeds)}") if tqdm else None
    progress_lock = threading.Lock()

    def worker() -> None:
        while True:
            try:
                attempt_idx, sample_idx, seed = task_queue.get_nowait()
            except queue.Empty:
                break
            try:
                if mode == "retry":
                    with solved_lock:
                        if sample_idx in solved:
                            result = RolloutResult(sample_idx, attempt_idx, seed, True, 0, 0.0, skipped=True)
                            with results_lock:
                                results.append(result)
                            if output_dir:
                                save_attempt(output_dir, result)
                            continue

                result = run_rollout(
                    sample_idx=sample_idx,
                    attempt_idx=attempt_idx,
                    seed=seed,
                    client=get_client(),
                    model=model,
                    max_steps=max_steps,
                    history_length=history_length,
                    dim_room=dim_room,
                    num_boxes=num_boxes,
                    search_depth=search_depth,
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
                if progress:
                    with progress_lock:
                        progress.update(1)
                task_queue.task_done()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
    for thread in threads:
        thread.start()
    task_queue.join()
    if progress:
        progress.close()
    return results


def compute_metrics(results: List[RolloutResult], mode: str, n: int, k: int) -> Dict[str, Any]:
    if mode == "avg":
        per_attempt = []
        for attempt_idx in range(k):
            values = [result.success for result in results if result.attempt_idx == attempt_idx]
            per_attempt.append(sum(values) / len(values) if values else 0.0)
        return {
            "mode": "avg",
            "metric": "pass@1_mean_over_runs",
            "k": k,
            "n_samples": n,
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
        "mode": "retry",
        "metric": f"pass@{k}",
        "k": k,
        "n_samples": n,
        "passk": len(solved) / n if n else 0.0,
        "solved_count": len(solved),
        "cumulative_success_rate_per_attempt": curve,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", required=True, help="Path to a JSON file with train/test seed lists")
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--mode", required=True, choices=["avg", "retry"])
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--dim-room", type=int, nargs=2, default=[6, 6])
    parser.add_argument("--num-boxes", type=int, default=1)
    parser.add_argument("--search-depth", type=int, default=30)
    parser.add_argument("--history-length", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.seeds, encoding="utf-8") as f:
        seed_data = json.load(f)
    seeds = list(seed_data[args.split])
    if args.max_samples is not None:
        seeds = seeds[: args.max_samples]

    if args.output_dir:
        Path(args.output_dir, "samples").mkdir(parents=True, exist_ok=True)

    results = run_evaluation(
        seeds=seeds,
        mode=args.mode,
        k=args.k,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        max_steps=args.max_steps,
        history_length=args.history_length,
        dim_room=tuple(args.dim_room),
        num_boxes=args.num_boxes,
        search_depth=args.search_depth,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        workers=args.workers,
        output_dir=args.output_dir,
    )
    metrics = compute_metrics(results, args.mode, len(seeds), args.k)
    print(json.dumps(metrics, indent=2))

    if args.output_dir:
        summary = {
            "timestamp": now_iso(),
            "config": vars(args),
            "metrics": metrics,
            "rollouts": [
                {
                    "sample_idx": result.sample_idx,
                    "attempt_idx": result.attempt_idx,
                    "seed": result.seed,
                    "success": result.success,
                    "total_steps": result.steps,
                    "episode_reward": result.episode_reward,
                    "skipped": result.skipped,
                }
                for result in results
            ],
        }
        with Path(args.output_dir, "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

