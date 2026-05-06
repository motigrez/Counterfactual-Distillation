#!/usr/bin/env python3
"""
Sokoban 训练数据收集脚本

目录结构：
  samples/
    sample_XXXXX/
      group_XX/
        attempt_XXX.json   (含 branch_id, parent_id, rollback_step, detailed_steps 等)
        group_summary.json (含 success, first_try_success, success_attempt_nums 等)

数据收集策略：
1. first_try_success  ：首次成功，直接采样 30% 轨迹步骤
2. non_first_try_success：非首次成功：
     - 恢复缺失步骤（从父分支补全 prompt/model_output 为 null 的步骤，只补一层）
     - 采样 30% 轨迹步骤
     - 收集当前 attempt 的 rollback 数据（rollback_step 对应的 action 步骤，去掉 experience）
     - 收集父分支的 rollback 数据（一层，不再递归）
3. failed             ：失败，随机从所有 group 中收集 2 个 rollback 数据

所谓 rollback 数据 = detailed_steps[rollback_step] 的 prompt（去除 experience 提示）+ model_output

用法示例：
    python our/sokoban/collect_sokoban_data.py \\
        --data_dir our/sokoban/training_data/qwen2.5_7b_grpo_step150/samples \\
        --output   our/sokoban/training_data/qwen2.5_7b_grpo_step150/sokoban_train.parquet \\
        --sample_rate 0.3 --seed 42
"""

import argparse
import json
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

from datasets import Dataset  # ty:ignore[unresolved-import]
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────

def remove_experience_from_prompt(prompt: str) -> str:
    """移除 action prompt 中的 '💡 Experience from previous attempt:' 部分"""
    pattern = r"\n\n💡 Experience from previous attempt:.*$"
    return re.sub(pattern, "", prompt, flags=re.DOTALL)


def load_all_attempts_in_group(group_dir: Path) -> Dict[str, dict]:
    """
    加载一个 group 目录下所有 attempt_XXX.json，
    返回以 branch_id 为 key 的字典。
    """
    all_attempts: Dict[str, dict] = {}
    for attempt_file in group_dir.iterdir():
        if not attempt_file.name.startswith("attempt_") or attempt_file.suffix != ".json":
            continue
        try:
            with open(attempt_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            branch_id = data.get("branch_id")
            if branch_id is not None:
                all_attempts[branch_id] = data
        except Exception as e:
            print(f"Error loading {attempt_file}: {e}")
    return all_attempts


# ─────────────────────────────────────────────────────────────────────────────
# 步骤恢复
# ─────────────────────────────────────────────────────────────────────────────

def restore_detailed_steps(attempt_data: dict, all_attempts: Dict[str, dict]) -> List[dict]:
    """
    补全 detailed_steps 中 prompt/model_output 为 null 的步骤。

    发生 rollback 时，rollback_step 之前的步骤是 replay 的（prompt/model_output 为 null）。
    从直接父分支的 detailed_steps 中恢复这些步骤（只恢复一层，不递归）。
    """
    rollback_step = attempt_data.get("rollback_step")
    detailed_steps = attempt_data.get("detailed_steps", [])

    if rollback_step is None:
        return detailed_steps

    parent_id = attempt_data.get("parent_id")
    if not parent_id or parent_id not in all_attempts:
        return detailed_steps

    parent_data = all_attempts[parent_id]
    parent_steps_map: Dict[int, dict] = {
        s["step"]: s for s in parent_data.get("detailed_steps", [])
    }

    restored: List[dict] = []
    for step_data in detailed_steps:
        step_num = step_data.get("step", 0)
        # rollback_step 之前的步骤且缺少 prompt/model_output 时从父分支补全
        if step_num < rollback_step and (
            not step_data.get("prompt") or not step_data.get("model_output")
        ):
            parent_step = parent_steps_map.get(step_num)
            if (
                parent_step
                and parent_step.get("prompt")
                and parent_step.get("model_output")
            ):
                merged = dict(step_data)
                merged["prompt"] = parent_step["prompt"]
                merged["model_output"] = parent_step["model_output"]
                restored.append(merged)
                continue
        restored.append(step_data)

    return restored


# ─────────────────────────────────────────────────────────────────────────────
# rollback 数据提取
# ─────────────────────────────────────────────────────────────────────────────

def get_rollback_sample(
    attempt_data: dict, all_attempts: Dict[str, dict]
) -> Optional[Dict[str, Any]]:
    """
    提取一个 attempt 的 rollback 数据：
      rollback_step 对应的 action 步骤 prompt（去除 experience 提示）+ model_output

    返回格式：{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}
    若无法提取则返回 None。
    """
    rollback_step = attempt_data.get("rollback_step")
    if rollback_step is None:
        return None

    detailed_steps = restore_detailed_steps(attempt_data, all_attempts)

    for step_data in detailed_steps:
        if step_data.get("step") == rollback_step:
            prompt = step_data.get("prompt")
            model_output = step_data.get("model_output")
            if prompt and model_output:
                cleaned_prompt = remove_experience_from_prompt(prompt)
                return {
                    "messages": [
                        {"role": "user", "content": cleaned_prompt},
                        {"role": "assistant", "content": model_output},
                    ]
                }

    return None


# ─────────────────────────────────────────────────────────────────────────────
# 三种收集策略
# ─────────────────────────────────────────────────────────────────────────────

def collect_first_try_success(
    attempt_data: dict,
    sample_rate: float = 0.3,
    meta: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    首次成功：采样 30% 的轨迹步骤（有 prompt 和 model_output 的步骤）。
    """
    meta = meta or {}
    detailed_steps = attempt_data.get("detailed_steps", [])
    valid_steps = [
        s for s in detailed_steps if s.get("prompt") and s.get("model_output")
    ]
    if not valid_steps:
        return []

    num_samples = max(1, int(len(valid_steps) * sample_rate))
    sampled = random.sample(valid_steps, min(num_samples, len(valid_steps)))

    return [
        {
            "messages": [
                {"role": "user", "content": s["prompt"]},
                {"role": "assistant", "content": s["model_output"]},
            ],
            "data_type": "trajectory",
            "category": "first_try_success",
            "step": s.get("step"),
            **meta,
        }
        for s in sampled
    ]


def collect_non_first_try_success(
    attempt_data: dict,
    all_attempts: Dict[str, dict],
    sample_rate: float = 0.3,
    meta: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    非首次成功：
    1. 恢复缺失步骤
    2. 采样 30% 轨迹步骤
    3. 收集当前 attempt 的 rollback 数据
    4. 收集直接父分支的 rollback 数据（只一层）
    """
    meta = meta or {}
    samples: List[Dict[str, Any]] = []

    # 1+2. 恢复步骤并采样轨迹
    detailed_steps = restore_detailed_steps(attempt_data, all_attempts)
    valid_steps = [
        s for s in detailed_steps if s.get("prompt") and s.get("model_output")
    ]
    if valid_steps:
        num_samples = max(1, int(len(valid_steps) * sample_rate))
        sampled = random.sample(valid_steps, min(num_samples, len(valid_steps)))
        for s in sampled:
            samples.append(
                {
                    "messages": [
                        {"role": "user", "content": s["prompt"]},
                        {"role": "assistant", "content": s["model_output"]},
                    ],
                    "data_type": "trajectory",
                    "category": "non_first_try_success",
                    "step": s.get("step"),
                    **meta,
                }
            )

    # 3. 当前 attempt 的 rollback 数据
    rb_sample = get_rollback_sample(attempt_data, all_attempts)
    if rb_sample:
        rb_sample.update(
            {
                "data_type": "rollback",
                "category": "non_first_try_success",
                "rollback_step": attempt_data.get("rollback_step"),
                **meta,
            }
        )
        samples.append(rb_sample)

    # 4. 直接父分支的 rollback 数据（一层）
    parent_id = attempt_data.get("parent_id")
    if parent_id and parent_id in all_attempts:
        parent_data = all_attempts[parent_id]
        parent_rb = get_rollback_sample(parent_data, all_attempts)
        if parent_rb:
            # 父分支的元信息
            parent_meta = {
                k: v for k, v in meta.items()
                if k not in ("attempt_num", "branch_id")
            }
            parent_meta["attempt_num"] = parent_data.get("attempt_num")
            parent_meta["branch_id"] = parent_data.get("branch_id")
            parent_rb.update(
                {
                    "data_type": "rollback",
                    "category": "non_first_try_success",
                    "rollback_step": parent_data.get("rollback_step"),
                    **parent_meta,
                }
            )
            samples.append(parent_rb)

    return samples


def collect_failed_sample(
    sample_dir: Path,
    sample_idx: int,
) -> List[Dict[str, Any]]:
    """
    失败任务：遍历所有 group，随机收集 2 个 rollback 数据。
    """
    candidates: List[Dict[str, Any]] = []

    for group_dir in sorted(sample_dir.iterdir()):
        if not group_dir.is_dir() or not group_dir.name.startswith("group"):
            continue

        all_attempts = load_all_attempts_in_group(group_dir)

        for branch_id, attempt_data in all_attempts.items():
            rollback_step = attempt_data.get("rollback_step")
            if rollback_step is None:
                continue

            detailed_steps = restore_detailed_steps(attempt_data, all_attempts)
            for step_data in detailed_steps:
                if step_data.get("step") == rollback_step:
                    prompt = step_data.get("prompt")
                    model_output = step_data.get("model_output")
                    if prompt and model_output:
                        candidates.append(
                            {
                                "prompt": prompt,
                                "model_output": model_output,
                                "group": group_dir.name,
                                "attempt_num": attempt_data.get("attempt_num"),
                                "branch_id": branch_id,
                                "rollback_step": rollback_step,
                            }
                        )
                    break

    if not candidates:
        return []

    selected = random.sample(candidates, min(2, len(candidates)))
    return [
        {
            "messages": [
                {
                    "role": "user",
                    "content": remove_experience_from_prompt(c["prompt"]),
                },
                {"role": "assistant", "content": c["model_output"]},
            ],
            "data_type": "rollback",
            "category": "failed",
            "sample_idx": sample_idx,
            "group": c["group"],
            "attempt_num": c["attempt_num"],
            "branch_id": c["branch_id"],
            "rollback_step": c["rollback_step"],
        }
        for c in selected
    ]


# ─────────────────────────────────────────────────────────────────────────────
# 状态判断
# ─────────────────────────────────────────────────────────────────────────────

def determine_sample_status(
    sample_dir: Path,
) -> Tuple[str, Optional[dict], Optional[Path]]:
    """
    判断一个 sample 目录的状态。

    返回 (status, successful_attempt_data, successful_group_dir)
      status: "first_try_success" | "non_first_try_success" | "failed"
    """
    for group_dir in sorted(sample_dir.iterdir()):
        if not group_dir.is_dir() or not group_dir.name.startswith("group"):
            continue

        summary_path = group_dir / "group_summary.json"
        if not summary_path.exists():
            continue

        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)
        except Exception as e:
            print(f"Error reading {summary_path}: {e}")
            continue

        if not summary.get("success"):
            continue

        # 找到成功的 attempt
        success_attempt_nums = summary.get("success_attempt_nums", [])
        if not success_attempt_nums:
            continue

        attempt_num = success_attempt_nums[0]
        attempt_file = group_dir / f"attempt_{attempt_num:03d}.json"
        if not attempt_file.exists():
            continue

        try:
            with open(attempt_file, "r", encoding="utf-8") as f:
                successful_attempt_data = json.load(f)
        except Exception as e:
            print(f"Error reading {attempt_file}: {e}")
            continue

        if summary.get("first_try_success"):
            return "first_try_success", successful_attempt_data, group_dir
        else:
            return "non_first_try_success", successful_attempt_data, group_dir

    return "failed", None, None


# ─────────────────────────────────────────────────────────────────────────────
# 主逻辑
# ─────────────────────────────────────────────────────────────────────────────

def collect_data_from_directory(
    data_dir: str,
    sample_rate: float = 0.3,
    output_file: str = "sokoban_training_data.parquet",
    seed: int = 42,
) -> None:
    random.seed(seed)
    data_path = Path(data_dir)
    all_samples: List[Dict[str, Any]] = []

    # 任务计数
    task_stats: Dict[str, int] = {
        "first_try_success": 0,
        "non_first_try_success": 0,
        "failed": 0,
    }
    # 样本计数
    sample_stats: Dict[str, int] = {
        "first_try_trajectory": 0,
        "non_first_try_trajectory": 0,
        "non_first_try_rollback": 0,
        "failed_rollback": 0,
    }

    sample_dirs = sorted(
        [d for d in data_path.iterdir() if d.is_dir() and d.name.startswith("sample_")]
    )
    print(f"Found {len(sample_dirs)} sample directories")

    for sample_dir in tqdm(sample_dirs, desc="Processing samples"):
        try:
            # 从目录名解析 sample_idx
            sample_idx = int(sample_dir.name.split("_")[-1])
        except ValueError:
            sample_idx = -1

        try:
            status, successful_attempt, group_dir = determine_sample_status(sample_dir)
            task_stats[status] += 1

            if status == "first_try_success" and successful_attempt:
                meta = {
                    "sample_idx": sample_idx,
                    "group": group_dir.name if group_dir else None,
                    "attempt_num": successful_attempt.get("attempt_num"),
                    "branch_id": successful_attempt.get("branch_id"),
                }
                samples = collect_first_try_success(successful_attempt, sample_rate, meta)
                all_samples.extend(samples)
                sample_stats["first_try_trajectory"] += len(samples)

            elif status == "non_first_try_success" and successful_attempt and group_dir:
                all_attempts = load_all_attempts_in_group(group_dir)
                meta = {
                    "sample_idx": sample_idx,
                    "group": group_dir.name,
                    "attempt_num": successful_attempt.get("attempt_num"),
                    "branch_id": successful_attempt.get("branch_id"),
                }
                samples = collect_non_first_try_success(
                    successful_attempt, all_attempts, sample_rate, meta
                )
                all_samples.extend(samples)
                for s in samples:
                    if s.get("data_type") == "trajectory":
                        sample_stats["non_first_try_trajectory"] += 1
                    elif s.get("data_type") == "rollback":
                        sample_stats["non_first_try_rollback"] += 1

            elif status == "failed":
                samples = collect_failed_sample(sample_dir, sample_idx)
                all_samples.extend(samples)
                sample_stats["failed_rollback"] += len(samples)

        except Exception as e:
            print(f"Error processing {sample_dir}: {e}")
            continue

    total = len(all_samples)
    traj_total = sample_stats["first_try_trajectory"] + sample_stats["non_first_try_trajectory"]
    rb_total = sample_stats["non_first_try_rollback"] + sample_stats["failed_rollback"]

    print("\n" + "=" * 64)
    print("Data Collection Statistics")
    print("=" * 64)
    print(f"  {'Task breakdown':40s}  {'Tasks':>6}  {'Samples':>7}")
    print("  " + "-" * 58)
    print(
        f"  {'First-try success':40s}  {task_stats['first_try_success']:>6}  "
        f"{sample_stats['first_try_trajectory']:>7}  (trajectory)"
    )
    print(
        f"  {'Non-first-try success':40s}  {task_stats['non_first_try_success']:>6}  "
        f"{sample_stats['non_first_try_trajectory'] + sample_stats['non_first_try_rollback']:>7}"
    )
    print(
        f"  {'  ├ trajectory steps':40s}  {'':>6}  "
        f"{sample_stats['non_first_try_trajectory']:>7}"
    )
    print(
        f"  {'  └ rollback steps':40s}  {'':>6}  "
        f"{sample_stats['non_first_try_rollback']:>7}"
    )
    print(
        f"  {'Failed':40s}  {task_stats['failed']:>6}  "
        f"{sample_stats['failed_rollback']:>7}  (rollback)"
    )
    print("  " + "-" * 58)
    print(
        f"  {'Total':40s}  "
        f"{sum(task_stats.values()):>6}  {total:>7}"
    )
    print("  " + "-" * 58)
    print(f"  {'  ├ trajectory samples':40s}  {'':>6}  {traj_total:>7}")
    print(f"  {'  └ rollback samples':40s}  {'':>6}  {rb_total:>7}")
    print("=" * 64)

    if all_samples:
        os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
        dataset = Dataset.from_list(all_samples)
        dataset.to_parquet(output_file)
        print(f"\nData saved to {output_file}")
        print(f"Dataset size: {len(dataset)} samples")
    else:
        print("\nNo samples collected!")


# ─────────────────────────────────────────────────────────────────────────────
# 命令行入口
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect Sokoban rollback training data from collected samples"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Path to the samples directory (contains sample_XXXXX/ subdirs)",
    )
    parser.add_argument(
        "--sample_rate",
        type=float,
        default=0.3,
        help="Fraction of trajectory steps to sample (default: 0.3)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="sokoban_training_data.parquet",
        help="Output parquet file path (default: sokoban_training_data.parquet)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    args = parser.parse_args()

    collect_data_from_directory(
        data_dir=args.data_dir,
        sample_rate=args.sample_rate,
        output_file=args.output,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
