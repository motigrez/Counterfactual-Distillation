"""
Sokoban 评估脚本（固定种子 + avg / retry 模式）

用法示例：
    # 先生成种子文件（只需一次）
    python examples/eval/gen_sokoban_seeds.py --train-size 5000 --test-size 500

    # avg 模式：pass@1，每个样本跑 k 次，取每轮全体平均成功率，再对 k 轮平均
    python examples/eval/eval_sokoban_passk.py \\
        --seeds examples/eval/sokoban_seeds.json --split test \\
        --mode avg --k 4 \\
        --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-3B-Instruct \\
        --workers 32

    # retry 模式：pass@k，每个样本最多尝试 k 次，有一次成功即算成功
    python examples/eval/eval_sokoban_passk.py \\
        --seeds examples/eval/sokoban_seeds.json --split test \\
        --mode retry --k 8 \\
        --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-3B-Instruct \\
        --workers 32
"""

import argparse
import json
import os
import queue
import sys
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from tqdm import tqdm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agent_system.environments.env_package.sokoban.sokoban.env import SokobanEnv
from agent_system.environments.prompts.sokoban import (
    SOKOBAN_TEMPLATE,
    SOKOBAN_TEMPLATE_NO_HIS,
)

try:
    from openai import OpenAI  # ty:ignore[unresolved-import]
except ImportError:
    raise ImportError("请先安装 openai 包：pip install openai")


# ─────────────────────────────────────────────────────────────────────────────
# 动作解析（与训练中 sokoban_projection 保持一致）
# ─────────────────────────────────────────────────────────────────────────────

ACTION_TEXT_TO_INT = {"up": 1, "down": 2, "left": 3, "right": 4}
ACTION_INT_TO_TEXT = {0: "Still", 1: "Up", 2: "Down", 3: "Left", 4: "Right"}


def parse_action(response: str) -> Tuple[int, bool]:
    """解析 <action>…</action>，同时检查 <think>…</think> 存在性。"""
    text = response.lower()
    s = text.find("<action>")
    e = text.find("</action>")
    has_think = "<think>" in text and "</think>" in text

    if s == -1 or e == -1 or not has_think:
        return 0, False

    extracted = text[s + len("<action>"):e].strip()
    for name, val in ACTION_TEXT_TO_INT.items():
        if name in extracted:
            return val, True
    return 0, False


# ─────────────────────────────────────────────────────────────────────────────
# Prompt 构建（与训练时 build_text_obs 完全一致）
# ─────────────────────────────────────────────────────────────────────────────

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
    obs_win = recent_obs[-valid_len:]
    act_win = recent_act[-valid_len:]
    history_str = "".join(
        f"\nStep {i + 1}:\nObservation:\n{o}\nAction: {a}"
        for i, (o, a) in enumerate(zip(obs_win, act_win))
    )
    return SOKOBAN_TEMPLATE.format(
        step_count=current_step,
        history_length=valid_len,
        action_history=history_str,
        current_step=current_step + 1,
        current_observation=current_obs,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 单次 rollout
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RolloutResult:
    sample_idx: int
    attempt_idx: int
    seed: int
    success: bool
    steps: int
    episode_reward: float
    skipped: bool = False   # retry 模式：该样本已在前次成功，直接跳过
    steps_detail: List[dict] = field(default_factory=list)  # 每步交互详情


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
    step = 0
    info = {}
    steps_detail: List[dict] = []

    while step < max_steps:
        prompt = build_prompt(obs_text, history_length, recent_obs, recent_act, step)
        obs_before = obs_text

        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            response_text = resp.choices[0].message.content or ""
        except Exception as e:
            response_text = ""

        action_int, action_valid = parse_action(response_text)

        recent_obs.append(obs_text)
        recent_act.append(ACTION_INT_TO_TEXT[action_int])
        # 只保留最近 history_length+1 条，避免内存无限增长
        if len(recent_obs) > history_length + 1:
            recent_obs.pop(0)
            recent_act.pop(0)

        obs_text, reward, done, info = env.step(action_int)
        episode_reward += reward
        step += 1

        steps_detail.append({
            "step": step,
            "obs_before": obs_before,
            "prompt": prompt,
            "response": response_text,
            "action_valid": action_valid,
            "action_int": action_int,
            "action_text": ACTION_INT_TO_TEXT[action_int],
            "obs_after": obs_text,
            "reward": float(reward),
            "done": bool(done),
            "info": {k: (bool(v) if isinstance(v, (bool,)) else v) for k, v in info.items()},
        })

        if done:
            break

    return RolloutResult(
        sample_idx=sample_idx,
        attempt_idx=attempt_idx,
        seed=seed,
        success=bool(info.get("won", False)),
        steps=step,
        episode_reward=episode_reward,
        steps_detail=steps_detail,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 队列 + Worker 线程池
#
# 入队顺序：先所有样本的 attempt=0，再所有样本的 attempt=1，以此类推。
#   for attempt_j in range(k):
#       for sample_i in range(n):
#           queue.put((attempt_j, sample_i, seeds[sample_i]))
#
# retry 模式：维护 solved_set，取到已成功样本直接跳过，不重复调用模型。
# ─────────────────────────────────────────────────────────────────────────────

def _save_attempt_file(output_dir: str, r: RolloutResult) -> None:
    """将单次 rollout 结果写入 output_dir/samples/sample_XXXX/attempt_XXX.json。"""
    sample_dir = os.path.join(output_dir, "samples", f"sample_{r.sample_idx:04d}")
    os.makedirs(sample_dir, exist_ok=True)
    attempt_path = os.path.join(sample_dir, f"attempt_{r.attempt_idx:03d}.json")
    data = {
        "sample_idx":     r.sample_idx,
        "attempt_idx":    r.attempt_idx,
        "seed":           r.seed,
        "success":        r.success,
        "total_steps":    r.steps,
        "episode_reward": r.episode_reward,
        "skipped":        r.skipped,
        "steps_detail":   r.steps_detail,
    }
    with open(attempt_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def run_evaluation(
    seeds: List[int],
    mode: str,
    k: int,
    client: OpenAI,
    model: str,
    max_steps: int,
    history_length: int,
    dim_room: Tuple[int, int],
    num_boxes: int,
    search_depth: int,
    temperature: float,
    max_tokens: int,
    n_workers: int,
    output_dir: Optional[str] = None,
) -> List[RolloutResult]:
    n = len(seeds)
    task_queue: "queue.Queue[Tuple[int, int, int]]" = queue.Queue()

    # 入队：attempt 优先
    for attempt_j in range(k):
        for sample_i, seed in enumerate(seeds):
            task_queue.put((attempt_j, sample_i, seed))

    total_tasks = task_queue.qsize()
    results: List[RolloutResult] = []
    results_lock = threading.Lock()

    # retry 模式：已成功样本集合
    solved_set: Set[int] = set()
    solved_lock = threading.Lock()

    # 进度条统计：retry=已解决唯一样本数，avg=成功 rollout 数
    stat_solved = [0]   # retry: unique solved samples; avg: successful rollouts
    stat_done   = [0]   # 已完成的非 skipped 任务数（用于 avg 计算成功率）
    stat_lock   = threading.Lock()

    pbar = tqdm(total=total_tasks, desc=f"[{mode}] k={k}, n={n}")
    pbar_lock = threading.Lock()

    def worker():
        while True:
            try:
                attempt_j, sample_i, seed = task_queue.get_nowait()
            except queue.Empty:
                break

            try:
                # retry 模式：已成功则跳过，不调用模型
                if mode == "retry":
                    with solved_lock:
                        already_solved = sample_i in solved_set
                    if already_solved:
                        r = RolloutResult(
                            sample_idx=sample_i,
                            attempt_idx=attempt_j,
                            seed=seed,
                            success=True,
                            steps=0,
                            episode_reward=0.0,
                            skipped=True,
                        )
                        with results_lock:
                            results.append(r)
                        if output_dir:
                            _save_attempt_file(output_dir, r)
                        with pbar_lock:
                            pbar.update(1)
                            # skipped 说明该样本已在前轮解决，不更新计数器
                        task_queue.task_done()
                        continue

                r = run_rollout(
                    sample_idx=sample_i,
                    attempt_idx=attempt_j,
                    seed=seed,
                    client=client,
                    model=model,
                    max_steps=max_steps,
                    history_length=history_length,
                    dim_room=dim_room,
                    num_boxes=num_boxes,
                    search_depth=search_depth,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

                if mode == "retry" and r.success:
                    with solved_lock:
                        solved_set.add(sample_i)

                # 更新成功计数器
                with stat_lock:
                    stat_done[0] += 1
                    if mode == "retry":
                        with solved_lock:
                            stat_solved[0] = len(solved_set)
                    else:  # avg
                        if r.success:
                            stat_solved[0] += 1

                with results_lock:
                    results.append(r)
                if output_dir:
                    _save_attempt_file(output_dir, r)

            except Exception as ex:
                r = RolloutResult(
                    sample_idx=sample_i,
                    attempt_idx=attempt_j,
                    seed=seed,
                    success=False,
                    steps=0,
                    episode_reward=0.0,
                )
                with results_lock:
                    results.append(r)
                if output_dir:
                    _save_attempt_file(output_dir, r)
                with stat_lock:
                    stat_done[0] += 1
                tqdm.write(f"[ERROR] sample={sample_i} attempt={attempt_j}: {ex}")

            finally:
                with pbar_lock:
                    pbar.update(1)
                    with stat_lock:
                        _solved = stat_solved[0]
                        _done   = stat_done[0]
                    if mode == "retry":
                        pbar.set_postfix(solved=f"{_solved}/{n}")
                    else:
                        _rate = _solved / _done if _done > 0 else 0.0
                        pbar.set_postfix(success=f"{_solved}/{_done}", sr=f"{_rate:.3f}")
                task_queue.task_done()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(n_workers)]
    for t in threads:
        t.start()
    task_queue.join()
    pbar.close()

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 指标计算
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics_avg(results: List[RolloutResult], n: int, k: int) -> dict:
    """
    avg 模式：
      每个 attempt_j 对全体样本取成功率 sr_j，最终返回 mean(sr_0, …, sr_{k-1})。
    """
    # 按 attempt_j 分组
    table: Dict[int, Dict[int, bool]] = {}
    for r in results:
        table.setdefault(r.attempt_idx, {})[r.sample_idx] = r.success

    per_attempt_sr: List[float] = []
    for j in range(k):
        if j not in table:
            continue
        sr = float(np.mean(list(table[j].values())))
        per_attempt_sr.append(sr)

    avg_sr = float(np.mean(per_attempt_sr)) if per_attempt_sr else 0.0
    return {
        "mode": "avg",
        "metric": "pass@1 (mean over k runs)",
        "k": k,
        "n_samples": n,
        "per_attempt_success_rate": per_attempt_sr,
        "avg_success_rate": avg_sr,
    }


def compute_metrics_retry(results: List[RolloutResult], n: int, k: int) -> dict:
    """
    retry 模式：
      ever_solved[i] = True if 任意非 skipped attempt 成功
      pass@k = mean(ever_solved)
      同时给出每个 attempt 之后的累计成功率曲线。
    """
    ever_solved: Dict[int, bool] = {i: False for i in range(n)}
    for r in results:
        if r.success and not r.skipped:
            ever_solved[r.sample_idx] = True
        elif r.success and r.skipped:
            # 由于 skipped 的一定是之前已成功的，也算
            ever_solved[r.sample_idx] = True

    # 按 attempt 顺序累计成功数（只统计真实执行的结果）
    newly_solved_per_attempt: Dict[int, Set[int]] = {j: set() for j in range(k)}
    for r in results:
        if r.success and not r.skipped:
            newly_solved_per_attempt[r.attempt_idx].add(r.sample_idx)

    solved_so_far: Set[int] = set()
    cumulative_sr: List[float] = []
    for j in range(k):
        solved_so_far |= newly_solved_per_attempt[j]
        cumulative_sr.append(len(solved_so_far) / n)

    solved_count = sum(ever_solved.values())
    passk = solved_count / n

    return {
        "mode": "retry",
        "metric": f"pass@{k}",
        "k": k,
        "n_samples": n,
        "passk": passk,
        "solved_count": solved_count,
        "cumulative_success_rate_per_attempt": cumulative_sr,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Sokoban 评估脚本（固定种子）")

    # 种子文件
    parser.add_argument("--seeds", required=True,
                        help="由 gen_sokoban_seeds.py 生成的 JSON 种子文件路径")
    parser.add_argument("--split", default="test", choices=["train", "test"],
                        help="使用训练集还是测试集种子（default: test）")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="只取前 N 个样本（调试用，默认全部）")

    # 评估模式
    parser.add_argument("--mode", required=True, choices=["avg", "retry"],
                        help=(
                            "avg:   pass@1，每个样本独立跑 k 次，"
                            "每轮对所有样本取均值后再对 k 轮取均值；\n"
                            "retry: pass@k，每个样本最多 k 次，有一次成功即算成功"
                        ))
    parser.add_argument("--k", type=int, default=4,
                        help="avg=每个样本跑几次; retry=每个样本最多尝试几次")

    # API
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key",  default="EMPTY")
    parser.add_argument("--model",    required=True)

    # 并行
    parser.add_argument("--workers", type=int, default=32,
                        help="并行 worker 线程数")

    # 环境参数（与训练脚本保持一致）
    parser.add_argument("--max-steps",      type=int,   default=15)
    parser.add_argument("--dim-room",       type=int,   nargs=2, default=[6, 6])
    parser.add_argument("--num-boxes",      type=int,   default=1)
    parser.add_argument("--search-depth",   type=int,   default=30)
    parser.add_argument("--history-length", type=int,   default=2)

    # 生成参数
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens",  type=int,   default=512)

    # 输出
    parser.add_argument("--output-dir", type=str, default=None,
                        help="输出根目录：下含 samples/<sample_XXXX>/attempt_XXX.json 及 summary.json")

    args = parser.parse_args()

    # ── 加载种子 ──
    with open(args.seeds) as f:
        seed_data = json.load(f)
    seeds: List[int] = seed_data[args.split]
    if args.max_samples is not None:
        seeds = seeds[:args.max_samples]
    n = len(seeds)

    print("评估配置:")
    print(f"  模型          : {args.model}")
    print(f"  base_url      : {args.base_url}")
    print(f"  split         : {args.split}  ({n} 个样本)")
    print(f"  mode          : {args.mode}")
    print(f"  k             : {args.k}")
    print(f"  总入队任务数  : {n * args.k}  (入队顺序: attempt 优先，同 attempt 内按 sample 顺序)")
    print(f"  workers       : {args.workers}")
    print(f"  max_steps     : {args.max_steps}")
    print(f"  dim_room      : {args.dim_room}")
    print(f"  num_boxes     : {args.num_boxes}")
    print(f"  history_len   : {args.history_length}")
    print(f"  temperature   : {args.temperature}")
    print()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    # 准备 output_dir
    output_dir = args.output_dir
    if output_dir:
        os.makedirs(os.path.join(output_dir, "samples"), exist_ok=True)

    results = run_evaluation(
        seeds=seeds,
        mode=args.mode,
        k=args.k,
        client=client,
        model=args.model,
        max_steps=args.max_steps,
        history_length=args.history_length,
        dim_room=tuple(args.dim_room),
        num_boxes=args.num_boxes,
        search_depth=args.search_depth,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        n_workers=args.workers,
        output_dir=output_dir,
    )

    # ── 计算并打印指标 ──
    if args.mode == "avg":
        metrics = compute_metrics_avg(results, n, args.k)
        print("\n" + "=" * 60)
        print(f"  模式          : {metrics['metric']}")
        print(f"  样本数 n={n}   k={args.k}")
        sr_strs = "  ".join(f"attempt{j}: {sr:.4f}" for j, sr in enumerate(metrics["per_attempt_success_rate"]))
        print(f"  各轮成功率    : {sr_strs}")
        print(f"  最终平均成功率: {metrics['avg_success_rate']:.4f}")
        print("=" * 60)
    else:
        metrics = compute_metrics_retry(results, n, args.k)
        cumsr = metrics["cumulative_success_rate_per_attempt"]
        cumsr_strs = "  ".join(f"@{j+1}: {sr:.4f}" for j, sr in enumerate(cumsr))
        print("\n" + "=" * 60)
        print(f"  模式          : {metrics['metric']}")
        print(f"  样本数 n={n}   k={args.k}")
        print(f"  累计成功率    : {cumsr_strs}")
        print(f"  pass@{args.k}         : {metrics['passk']:.4f}   ({metrics['solved_count']}/{n} solved)")
        print("=" * 60)

    # ── 保存 summary.json ──
    if output_dir:
        # 每条 rollout 的摘要（不含 steps_detail，已分文件保存）
        rollout_summaries = [
            {
                "sample_idx":     r.sample_idx,
                "attempt_idx":    r.attempt_idx,
                "seed":           r.seed,
                "success":        r.success,
                "total_steps":    r.steps,
                "episode_reward": r.episode_reward,
                "skipped":        r.skipped,
            }
            for r in results
        ]
        summary_data = {
            "config":   vars(args),
            "metrics":  metrics,
            "rollouts": rollout_summaries,
        }
        summary_path = os.path.join(output_dir, "summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_data, f, ensure_ascii=False, indent=2)
        print(f"\nsummary.json 已保存 : {summary_path}")
        print(f"样本详情目录        : {os.path.join(output_dir, 'samples')}")


if __name__ == "__main__":
    main()
