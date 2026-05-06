"""
Sokoban Rollback 训练数据收集脚本（BFS 树搜索）

执行策略：
1. 使用 train split 的固定种子
2. 每个样本最多 15 步
3. 第 5、10 步触发 periodic regret（rollback 检查）
4. 步数用尽（15 步）且未成功时触发 failure regret
5. 每次 regret：让模型在 <step> 和 <experience> 中输出回滚目标步和经验
6. 回滚通过重放动作序列恢复环境状态
7. BFS 队列管理所有分支
8. 早停：
   - 根分支（attempt 1）成功 → 立即停止当前样本的 BFS
   - 成功分支数 ≥ 3 → 立即停止当前样本的 BFS
9. 全程保留所有步的 observation + action，供 rollback prompt 和 action prompt 使用

用法示例：
    # 先生成种子（只需一次）
    python our/sokoban/gen_sokoban_seeds.py --train-size 5000 --test-size 500

    python our/sokoban/collect_sokoban_rollback.py \\
        --seeds our/sokoban/sokoban_seeds.json \\
        --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-7B-Instruct \\
        --workers 8 --max-samples 100 \\
        --output-dir results/sokoban_rollback_train
"""

import argparse
import json
import os
import re
import sys
import traceback
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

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
# 常量
# ─────────────────────────────────────────────────────────────────────────────

ACTION_TEXT_TO_INT = {"up": 1, "down": 2, "left": 3, "right": 4}
ACTION_INT_TO_TEXT = {0: "Still", 1: "Up", 2: "Down", 3: "Left", 4: "Right"}

PERIODIC_REGRET_STEPS = [5, 10]   # 在完成第 5、10 步后触发 periodic rollback
MAX_STEPS = 15                     # 每个分支最多执行步数
DEFAULT_HISTORY_LENGTH = 2         # 与 eval 保持一致的滑动窗口大小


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


# ─────────────────────────────────────────────────────────────────────────────
# 正则
# ─────────────────────────────────────────────────────────────────────────────

_THINK_RE = re.compile(r"<\s*think\s*>.*?<\s*/\s*think\s*>", re.IGNORECASE | re.DOTALL)
_ACTION_RE = re.compile(r"<\s*action\s*>(.*?)<\s*/\s*action\s*>", re.IGNORECASE | re.DOTALL)
_STEP_RE = re.compile(r"<\s*step\s*>(.*?)<\s*/\s*step\s*>", re.IGNORECASE | re.DOTALL)
_EXPERIENCE_RE = re.compile(r"<\s*experience\s*>(.*?)<\s*/\s*experience\s*>", re.IGNORECASE | re.DOTALL)


# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────

def now_iso() -> str:
    return datetime.now().isoformat()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def dump_json(path: str, obj: Any) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def parse_action(response: str) -> Tuple[int, bool]:
    """解析 <action>…</action>，检查 <think> 存在性。返回 (action_int, is_valid)。"""
    text = response.lower()
    has_think = bool(_THINK_RE.search(text))
    m = _ACTION_RE.search(text)
    if not m or not has_think:
        return 0, False
    extracted = m.group(1).strip()
    for name, val in ACTION_TEXT_TO_INT.items():
        if name in extracted:
            return val, True
    return 0, False


def parse_rollback_response(text: str) -> Tuple[Optional[int], Optional[str]]:
    """解析 rollback 响应，提取 step 和 experience。"""
    if not text:
        return None, None
    t = _THINK_RE.sub("", text).strip()

    step_num: Optional[int] = None
    m_step = _STEP_RE.search(t)
    if m_step:
        mm = re.search(r"\d+", m_step.group(1))
        if mm:
            step_num = int(mm.group())

    experience: Optional[str] = None
    m_exp = _EXPERIENCE_RE.search(t)
    if m_exp:
        experience = m_exp.group(1).strip()

    return step_num, experience


def call_model(
    client: "OpenAI",
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    """调用模型，失败返回空字符串。"""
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


# ─────────────────────────────────────────────────────────────────────────────
# Prompt 构建
# ─────────────────────────────────────────────────────────────────────────────

def build_action_prompt(
    current_obs: str,
    history_obs: List[str],
    history_act: List[str],
    current_step: int,
    history_length: int = DEFAULT_HISTORY_LENGTH,
    experience: Optional[str] = None,
) -> str:
    """构建动作选择 prompt（与 eval 保持一致）。

    - 使用官方 SOKOBAN_TEMPLATE / SOKOBAN_TEMPLATE_NO_HIS。
    - 历史采用滑动窗口（最近 history_length 步），与 eval 一致。
    - experience 仅在 rollback 后的第一步追加，其余步为 None。
    """
    if current_step == 0 or history_length <= 0 or not history_act:
        prompt = SOKOBAN_TEMPLATE_NO_HIS.format(current_observation=current_obs)
    else:
        valid_len = min(len(history_act), history_length)
        obs_win = history_obs[-valid_len:]
        act_win = history_act[-valid_len:]
        history_str = "".join(
            f"\nStep {i + 1}:\nObservation:\n{o}\nAction: {a}"
            for i, (o, a) in enumerate(zip(obs_win, act_win))
        )
        prompt = SOKOBAN_TEMPLATE.format(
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
    """将历史 obs/act 格式化为 rollback prompt 中的轨迹字符串。"""
    lines = []
    for i, (obs, act) in enumerate(zip(history_obs, history_act), start=1):
        lines.append(f"🔷 [STEP {i}] 🔷\nObservation:\n{obs}\nAction: {act}")
    return "\n\n".join(lines)


def build_periodic_rollback_prompt(
    history_obs: List[str],
    history_act: List[str],
) -> str:
    n = len(history_act)
    traj = build_trajectory_str(history_obs, history_act)
    return PERIODIC_ROLLBACK_TEMPLATE.format(
        completed_steps=n,
        total_steps=n,
        trajectory=traj,
    )


def build_failure_rollback_prompt(
    history_obs: List[str],
    history_act: List[str],
) -> str:
    n = len(history_act)
    traj = build_trajectory_str(history_obs, history_act)
    return FAILURE_ROLLBACK_TEMPLATE.format(
        total_steps=n,
        trajectory=traj,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 数据结构
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Branch:
    """搜索树中的一个分支（对应一次 rollback 后的独立执行轨迹）。"""
    branch_id: str
    attempt_num: int
    depth: int
    parent_id: Optional[str]

    # rollback 信息（根分支为 None）
    rollback_step: Optional[int]          # 从第几步重新开始（1-indexed）
    rollback_experience: Optional[str]
    rollback_prompt: Optional[str] = None       # 产生此分支的 regret prompt
    rollback_model_output: Optional[str] = None # 模型的 regret 响应

    # 执行状态
    # action_sequence[:rollback_step-1] 是需要 replay 的动作
    action_sequence: List[str] = field(default_factory=list)
    # 对应每步执行前的 observation（含初始 obs）
    obs_sequence: List[str] = field(default_factory=list)

    status: str = "pending"      # pending / running / success / failed
    current_step: int = 0
    total_reward: float = 0.0
    success: bool = False

    detailed_steps: List[Dict[str, Any]] = field(default_factory=list)
    children: List[str] = field(default_factory=list)

    start_time: Optional[str] = None
    end_time: Optional[str] = None
    failure_reason: Optional[str] = None
    error: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────────────
# 核心：执行单个分支
# ─────────────────────────────────────────────────────────────────────────────

def execute_branch(
    branch: Branch,
    seed: int,
    config: Dict[str, Any],
    attempt_counter: Dict[str, int],
) -> Tuple[Branch, List["Branch"]]:
    """
    执行一个分支，返回 (updated_branch, new_child_branches)。

    逻辑：
    1. 创建新环境，reset(seed)
    2. Replay branch.action_sequence（到 rollback 点之前）
    3. 若有 rollback_step，则在该步用新决策（携带 experience）
    4. 继续执行，直到成功 / 步数耗尽
    5. 在第 5、10 步（periodic）及失败时触发 rollback 检查，产生子分支
    """
    branch.status = "running"
    branch.start_time = now_iso()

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
        env = SokobanEnv(
            mode="tiny_rgb_array",
            dim_room=dim_room,
            max_steps=max_steps,
            num_boxes=num_boxes,
            search_depth=search_depth,
        )
        obs_text, _ = env.reset(seed=seed)

        # ── 1. Replay 已有动作序列（到 rollback 点前）──
        # branch.action_sequence 存放 rollback 点之前的所有动作
        # obs_sequence 从 reset 后的初始 obs 开始，每步追加 obs_after
        history_obs: List[str] = []   # obs_before of each replayed step
        history_act: List[str] = []   # action of each replayed step

        total_reward = 0.0
        done = False
        info: Dict[str, Any] = {}

        for step_idx, action_text in enumerate(branch.action_sequence, start=1):
            obs_before = obs_text
            action_int = ACTION_TEXT_TO_INT.get(action_text.lower(), 0)

            history_obs.append(obs_before)
            history_act.append(ACTION_INT_TO_TEXT[action_int])

            obs_text, reward, done, info = env.step(action_int)
            total_reward += float(reward)

            branch.detailed_steps.append({
                "step": step_idx,
                "obs_before": obs_before,
                "prompt": None,
                "model_output": None,
                "action_text": ACTION_INT_TO_TEXT[action_int],
                "action_int": action_int,
                "action_valid": True,
                "obs_after": obs_text,
                "reward": float(reward),
                "done": bool(done),
                "info": {k: bool(v) if isinstance(v, bool) else v for k, v in info.items()},
                "replayed": True,
            })

            if done:
                break

        # replayed 结束后，current_step = len(branch.action_sequence)
        branch.current_step = len(branch.action_sequence)

        if done:
            branch.success = bool(info.get("won", False))
            branch.total_reward = total_reward
            branch.status = "success" if branch.success else "failed"
            branch.end_time = now_iso()
            return branch, new_branches

        # ── 2. 若有 rollback_step，在该步做新决策（携带 experience）──
        if branch.rollback_step is not None:
            obs_before = obs_text
            step_idx = branch.current_step + 1  # 当前要执行的步编号（1-indexed）

            prompt = build_action_prompt(
                current_obs=obs_before,
                history_obs=history_obs,
                history_act=history_act,
                current_step=branch.current_step,
                history_length=history_length,
                experience=branch.rollback_experience,
            )

            action_int, action_valid = 0, False
            response_text = ""
            for _try in range(3):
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

            branch.detailed_steps.append({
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
                "info": {k: bool(v) if isinstance(v, bool) else v for k, v in info.items()},
                "replayed": False,
                "from_rollback": True,
                "rollback_experience": branch.rollback_experience,
            })

            if done:
                branch.success = bool(info.get("won", False))
                branch.total_reward = total_reward
                branch.status = "success" if branch.success else "failed"
                branch.end_time = now_iso()
                return branch, new_branches

        # ── 3. 主执行循环 ──
        # 已触发的 periodic regret 步数集合，避免重复触发
        triggered_periodic: Set[int] = set()
        # 如果是从回滚后继续，祖先分支已经在 5/10 步触发过的，这里仍可能再次触发
        # （分支独立，每个分支自己的 current_step 计数即可）

        while not done and branch.current_step < max_steps:
            obs_before = obs_text
            step_idx = branch.current_step + 1  # 1-indexed

            prompt = build_action_prompt(
                current_obs=obs_before,
                history_obs=history_obs,
                history_act=history_act,
                current_step=branch.current_step,
                history_length=history_length,
                experience=None,  # 只在 rollback 后的第一步给 experience
            )

            action_int, action_valid = 0, False
            response_text = ""
            for _try in range(3):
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

            branch.detailed_steps.append({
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
                "info": {k: bool(v) if isinstance(v, bool) else v for k, v in info.items()},
                "replayed": False,
                "from_rollback": False,
            })

            if done:
                break

            # ── Periodic regret 触发检查 ──
            if branch.depth < max_depth and branch.current_step in PERIODIC_REGRET_STEPS:
                if branch.current_step not in triggered_periodic:
                    triggered_periodic.add(branch.current_step)

                    rollback_prompt = build_periodic_rollback_prompt(history_obs, history_act)
                    rollback_output = call_model(
                        client, model, rollback_prompt, temperature, max_tokens
                    )
                    rollback_step, rollback_exp = parse_rollback_response(rollback_output)

                    if rollback_step is not None and 1 <= rollback_step <= branch.current_step:
                        attempt_counter["count"] += 1
                        child_attempt = attempt_counter["count"]
                        child_id = f"{branch.branch_id}.{len(branch.children) + 1}"

                        # 子分支 action_sequence = 祖先动作序列的前 rollback_step-1 步
                        child_action_seq = list(branch.action_sequence[: rollback_step - 1])

                        child = Branch(
                            branch_id=child_id,
                            attempt_num=child_attempt,
                            depth=branch.depth + 1,
                            parent_id=branch.branch_id,
                            rollback_step=rollback_step,
                            rollback_experience=rollback_exp,
                            rollback_prompt=rollback_prompt,
                            rollback_model_output=rollback_output,
                            action_sequence=child_action_seq,
                        )
                        branch.children.append(child_id)
                        new_branches.append(child)

        # ── 4. 执行完成 ──
        branch.success = bool(info.get("won", False))
        branch.total_reward = total_reward
        branch.status = "success" if branch.success else "failed"
        branch.end_time = now_iso()

        # ── 5. Failure regret：步数耗尽且未成功 ──
        if not branch.success and branch.current_step >= max_steps and branch.depth < max_depth:
            rollback_prompt = build_failure_rollback_prompt(history_obs, history_act)
            rollback_output = call_model(
                client, model, rollback_prompt, temperature, max_tokens
            )
            rollback_step, rollback_exp = parse_rollback_response(rollback_output)

            if rollback_step is not None and 1 <= rollback_step <= branch.current_step:
                attempt_counter["count"] += 1
                child_attempt = attempt_counter["count"]
                child_id = f"{branch.branch_id}.{len(branch.children) + 1}"

                child_action_seq = list(branch.action_sequence[: rollback_step - 1])

                child = Branch(
                    branch_id=child_id,
                    attempt_num=child_attempt,
                    depth=branch.depth + 1,
                    parent_id=branch.branch_id,
                    rollback_step=rollback_step,
                    rollback_experience=rollback_exp,
                    rollback_prompt=rollback_prompt,
                    rollback_model_output=rollback_output,
                    action_sequence=child_action_seq,
                )
                branch.children.append(child_id)
                new_branches.append(child)

        return branch, new_branches

    except Exception as e:
        branch.status = "failed"
        branch.failure_reason = "exception"
        branch.error = str(e)
        branch.end_time = now_iso()
        traceback.print_exc()
        return branch, []


# ─────────────────────────────────────────────────────────────────────────────
# 核心：单个 group 的 BFS 树搜索
# ─────────────────────────────────────────────────────────────────────────────

def execute_group_search(
    sample_idx: int,
    seed: int,
    group_num: int,
    config: Dict[str, Any],
    output_dir: str,
) -> Dict[str, Any]:
    """
    对单个 seed 的单个 group 执行 BFS 树搜索。

    早停：
    - 根分支（attempt_num=1）成功 → 立即停止 BFS
    - 成功分支数 ≥ 3 → 立即停止 BFS
    """
    group_dir = os.path.join(
        output_dir, "samples", f"sample_{sample_idx:05d}", f"group_{group_num:02d}"
    )
    ensure_dir(group_dir)

    print(f"\n{'='*60}")
    print(f"Sample {sample_idx:05d}  seed={seed}  Group {group_num}  Tree Search")
    print(f"{'='*60}")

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

        print(f"  🌳 Branch {branch_id} (attempt={branch.attempt_num}, depth={branch.depth})")

        updated_branch, new_children = execute_branch(
            branch, seed, config, attempt_counter
        )
        all_branches[branch_id] = updated_branch

        # ── 保存分支结果 ──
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

        # ── 早停检查 ──
        if updated_branch.success:
            success_branches.append(updated_branch)
            if updated_branch.attempt_num == 1:
                first_try_success = True
                print(f"  ✅ First attempt succeeded! Stopping BFS.")
                break
            if len(success_branches) >= 3:
                print(f"  ✅ Reached 3 successful branches. Stopping BFS.")
                break

        # ── 注册并入队子分支 ──
        for child in new_children:
            all_branches[child.branch_id] = child
            bfs_queue.append(child.branch_id)

        # ── 防止无限膨胀 ──
        if len(all_branches) >= config.get("max_branches", 50):
            print(f"  ⚠️  Max branches ({config['max_branches']}) reached. Stopping BFS.")
            break

    # ── 生成 group 摘要 ──
    summary = {
        "sample_idx": sample_idx,
        "seed": seed,
        "group_num": group_num,
        "success": len(success_branches) > 0,
        "success_count": len(success_branches),
        "success_attempt_nums": [b.attempt_num for b in success_branches],
        "first_try_success": first_try_success,
        "total_attempts": len(all_branches),
        "timestamp": now_iso(),
        "attempts": {
            bid: {
                "attempt_num": b.attempt_num,
                "depth": b.depth,
                "status": b.status,
                "steps": b.current_step,
                "success": b.success,
                "children": b.children,
            }
            for bid, b in all_branches.items()
        },
    }
    dump_json(os.path.join(group_dir, "group_summary.json"), summary)

    status = "✅" if summary["success"] else "❌"
    print(f"  {status} Sample {sample_idx:05d} Group {group_num}: {len(success_branches)} success / {len(all_branches)} attempts")

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# 包装函数（用于 ProcessPoolExecutor）
# ─────────────────────────────────────────────────────────────────────────────

def _group_worker(args_tuple: Tuple) -> Dict[str, Any]:
    sample_idx, seed, group_num, config, output_dir = args_tuple
    try:
        return execute_group_search(sample_idx, seed, group_num, config, output_dir)
    except Exception as e:
        traceback.print_exc()
        return {
            "sample_idx": sample_idx,
            "seed": seed,
            "group_num": group_num,
            "success": False,
            "first_try_success": False,
            "error": str(e),
        }


# ─────────────────────────────────────────────────────────────────────────────
# 批量编排
# ─────────────────────────────────────────────────────────────────────────────

def batch_collect_data(args: argparse.Namespace) -> None:
    ensure_dir(args.output_dir)

    # ── 加载种子 ──
    with open(args.seeds) as f:
        seed_data = json.load(f)
    seeds: List[int] = seed_data[args.split]
    if args.max_samples is not None:
        seeds = seeds[: args.max_samples]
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
    }

    print("=" * 70)
    print("Sokoban Rollback 训练数据收集")
    print("=" * 70)
    print(f"  模型           : {config['model']}")
    print(f"  Base URL       : {config['base_url']}")
    print(f"  split          : {args.split}  ({n} 个样本)")
    print(f"  样本数         : {n}")
    print(f"  num_groups     : {num_groups}  (每个样本独立运行的 group 数)")
    print(f"  max_steps      : {config['max_steps']}")
    print(f"  history_length : {config['history_length']}  (action prompt 滑动窗口)")
    print(f"  Periodic regret: steps {PERIODIC_REGRET_STEPS}")
    print(f"  Failure regret : step {config['max_steps']} (若未解决)")
    print(f"  max_depth      : {config['max_depth']}")
    print(f"  max_branches   : {config['max_branches']}")
    print(f"  Workers        : {args.workers}")
    print(f"  Output dir     : {args.output_dir}")
    print("早停策略（每个样本每个 group 独立）：")
    print("  - group 根分支成功 → 停止该 group 的 BFS，且跳过该样本后续所有 group")
    print("  - group 成功分支数 ≥ 3 → 同上")
    print("=" * 70)

    # ── 按 group 优先顺序构建任务队列：group1 全部样本，再 group2，以此类推 ──
    job_queue: List[Tuple] = [
        (idx, seed, g, config, args.output_dir)
        for g in range(1, num_groups + 1)
        for idx, seed in enumerate(seeds)
    ]
    total_jobs = len(job_queue)
    print(f"  总 job 数: {total_jobs}  (= {n} 样本 × {num_groups} groups)")
    print(f"  执行顺序：先所有样本的 group1，再 group2，以此类推")
    print("=" * 70)

    # ── 执行状态追踪 ──
    # sample_idx → list of group summaries
    sample_group_results: Dict[int, List[Dict[str, Any]]] = {idx: [] for idx, _ in enumerate(seeds)}
    # 已经确认成功（触发早停）的 sample，跳过其后续 group
    successful_samples: Set[int] = set()
    completed_jobs = 0
    skipped_jobs = 0

    in_flight: Dict[Any, Tuple] = {}  # future → (sample_idx, group_num)
    job_iter = iter(job_queue)

    def _submit_next(executor: ProcessPoolExecutor) -> None:
        """尝试从 job_iter 中取出下一个未跳过的 job 并提交。"""
        nonlocal skipped_jobs
        for job in job_iter:
            s_idx = job[0]
            g_num = job[2]
            if s_idx in successful_samples:
                skipped_jobs += 1
                print(f"  ⏭️  跳过 sample {s_idx:05d} group {g_num}（已早停）")
                continue
            f = executor.submit(_group_worker, job)
            in_flight[f] = (s_idx, g_num)
            return

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        # 初始填满 worker 槽
        for _ in range(args.workers):
            _submit_next(executor)

        while in_flight:
            for future in as_completed(list(in_flight.keys())):
                s_idx, g_num = in_flight.pop(future)
                result = future.result()
                completed_jobs += 1

                sample_group_results[s_idx].append(result)

                # 早停判断：该 group 拿到了 first_try_success 或 success
                if result.get("first_try_success") or result.get("success"):
                    successful_samples.add(s_idx)

                # ── 打印当前进度 ──
                g_status = "✅" if result.get("success") else "❌"
                total_succeeded = len(successful_samples)
                print(
                    f"  [{completed_jobs}/{total_jobs - skipped_jobs}]"
                    f" {g_status} sample {s_idx:05d} group {g_num}"
                    f"  success={result.get('success')}"
                    f"  attempts={result.get('total_attempts', '?')}"
                    f"  | 当前已成功样本数: {total_succeeded}/{n}"
                )

                # 提交下一个 job
                _submit_next(executor)
                break  # 重新迭代 in_flight（避免 dict 变更问题）

    # ── 汇总统计 ──
    all_sample_summaries: List[Dict[str, Any]] = []
    for idx, seed in enumerate(seeds):
        group_results = sample_group_results[idx]
        any_success = any(r.get("success") for r in group_results)
        first_try = any(r.get("first_try_success") for r in group_results)
        all_sample_summaries.append({
            "sample_idx": idx,
            "seed": seed,
            "success": any_success,
            "first_try_success": first_try,
            "groups_run": len(group_results),
            "groups_success": sum(1 for r in group_results if r.get("success")),
            "group_results": group_results,
        })

    total = n
    succeeded = sum(1 for s in all_sample_summaries if s["success"])
    first_try_total = sum(1 for s in all_sample_summaries if s["first_try_success"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_summary = {
        "timestamp": timestamp,
        "config": config,
        "total_samples": total,
        "successful_samples": succeeded,
        "first_try_success_samples": first_try_total,
        "sample_success_rate": succeeded / total if total else 0.0,
        "total_jobs_run": completed_jobs,
        "total_jobs_skipped": skipped_jobs,
        "results": all_sample_summaries,
    }
    summary_path = os.path.join(args.output_dir, f"final_summary_{timestamp}.json")
    dump_json(summary_path, final_summary)

    print("\n" + "=" * 70)
    print("ALL DONE")
    print("=" * 70)
    print(f"  总样本数              : {total}")
    print((f"  成功样本数            : {succeeded}  ({succeeded/total*100:.1f}%)") if total else "  成功: 0")
    print(f"  首次 group 即成功样本 : {first_try_total}")
    print(f"  执行 jobs             : {completed_jobs}")
    print(f"  跳过 jobs（早停）     : {skipped_jobs}")
    print(f"  汇总文件              : {summary_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 命令行入口
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sokoban Rollback 训练数据收集脚本（BFS 树搜索）"
    )

    # 种子
    parser.add_argument("--seeds", default="our/sokoban/sokoban_seeds.json",
                        help="由 gen_sokoban_seeds.py 生成的 JSON 种子文件路径")
    parser.add_argument("--split", default="train", choices=["train", "test"],
                        help="使用训练集还是测试集种子（default: train）")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="只取前 N 个样本（调试用）")

    # API
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key",  default="EMPTY")
    parser.add_argument("--model",    required=True, help="模型名称")

    # 生成参数
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens",  type=int,   default=2048)

    # 环境参数
    parser.add_argument("--max-steps",    type=int,   default=MAX_STEPS)
    parser.add_argument("--dim-room",     type=int,   nargs=2, default=[6, 6])
    parser.add_argument("--num-boxes",    type=int,   default=1)
    parser.add_argument("--search-depth", type=int,   default=30)

    # 历史长度（action prompt 滑动窗口，与 eval 保持一致）
    parser.add_argument("--history-length", type=int, default=DEFAULT_HISTORY_LENGTH,
                        help="action prompt 中保留的历史步数（滑动窗口，默认 2）")

    # Group 参数
    parser.add_argument("--num-groups", type=int, default=8,
                        help="每个样本独立运行的 group 数（default: 8）")

    # 树搜索参数
    parser.add_argument("--max-depth",    type=int,   default=3,
                        help="分支的最大深度（根为 1）")
    parser.add_argument("--max-branches", type=int,   default=20,
                        help="每个 group 的最大分支总数")

    # 并行
    parser.add_argument("--workers", type=int,
                        default=min(4, os.cpu_count() or 4),
                        help="并行 worker 进程数")

    # 输出
    parser.add_argument("--output-dir", default="results/sokoban_rollback_train",
                        help="结果输出目录")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    batch_collect_data(args)


if __name__ == "__main__":
    main()
