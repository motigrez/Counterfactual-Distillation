#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ALFWorld Model Agent - Tree-based Rollback Search (Training Data Collection)

专门用于收集训练数据的版本，带有优化的早停机制：

执行策略：
1. 首先正常执行20个step
2. 从第20个step开始，每10轮询问模型rollback选择（20, 30, 40...）
3. 达到50轮视为失败，进行failure regret
4. Rollback时需要replay动作恢复环境状态和memory
5. Rollback后的下次regret时机：从rollback轮数开始计算，首次20轮，之后每10轮

早停策略（与example.py一致）：
1. Group级别：
   - 如果某个group的第一次attempt（根分支）就成功，立即停止当前group的BFS队列
   - 如果某个group的成功分支数量达到3个，立即停止当前group的BFS队列
   - 并且当前任务的所有后续group都不再执行
   
2. 已经提交的group不受影响，继续执行

树搜索策略：
- 每个任务使用树搜索策略
- 树最多3层
- 使用BFS策略
"""

import os
import re
import sys
import json
import yaml
import time
import argparse
import traceback
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Deque
from datetime import datetime
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field

from openai import OpenAI  # ty:ignore[unresolved-import]

# ALFWorld imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.'))
import textworld  # ty:ignore[unresolved-import]
from agent_system.environments.env_package.alfworld.alfworld.agents.environment.alfred_tw_env import (
    AlfredDemangler, AlfredExpert, AlfredExpertType
)


# =========================
# Templates
# =========================

ALFWORLD_TEMPLATE_NO_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment.
Your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

ALFWORLD_TEMPLATE = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

PERIODIC_ROLLBACK_CHECK_TEMPLATE = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}

You have already taken {completed_steps} step(s).

╔════════════════════════════════════════════════════════════════════╗
║                    🤔 TRAJECTORY REVIEW 🤔                          ║
╚════════════════════════════════════════════════════════════════════╝

You can review your entire trajectory above (Steps 1-{total_steps}, each marked with 🔷 [STEP X]).

Your goal is to assess whether there is any earlier step where:
- the chosen action was not optimal in hindsight, OR
- the trajectory started to become inefficient, overly exploratory, or unproductive, OR
- an alternative decision could plausibly lead to faster or more reliable progress.

If you identify such a step, you will have a chance to **go back to that step** and try a different approach, with the benefit of your current experience.

First, analyze the trajectory step-by-step within <think> </think> tags. Consider:
- What you discovered about the environment
- What you understand better about the task now
- Key insight that should guide a new attempt
- Which specific step (if any) should be revisited

Then, provide your final decision in the following format:
<step>
The step number to go back to (must be between 1 and {total_steps})
</step>

<experience>
A concise summary (2-3 sentences) of what you learned
</experience>

Note: Always wrap your reasoning in <think> </think> tags first, then provide your final answer using the <step> and <experience> tags. Both step and experience are required.
"""

FAILURE_ROLLBACK_CHECK_TEMPLATE = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}

You have already taken {total_steps} step(s), but the task failed without completing the objective.

╔════════════════════════════════════════════════════════════════════╗
║                    ⚠️ FAILURE ANALYSIS ⚠️                           ║
╚════════════════════════════════════════════════════════════════════╝

You can review your entire trajectory above (Steps 1-{total_steps}, each marked with 🔷 [STEP X]).

IMPORTANT:
Analyze your failed attempt and identify where things went wrong. You have a chance to go back to a specific step and try a different approach, with the benefit of your current experience.

First, carefully analyze the trajectory within <think> </think> tags. Consider:
1. Where did the path become unproductive or head in the wrong direction?
2. What key mistake, misconception, or missing insight did you identify?
3. What did you learn that will help you make better decisions?
4. What approach failed and why?
5. What you discovered about the environment
6. Key insight that should guide the new attempt

Then, provide your final decision in the following format:
<step>
The step number to go back to (must be between 1 and {total_steps})
</step>

<experience>
A concise summary (2-3 sentences) of what you learned
</experience>

Note: Always wrap your reasoning in <think> </think> tags first, then provide your final answer using the <step> and <experience> tags. Both step and experience are required.
"""


# =========================
# Regex
# =========================

_ACTION_BEGIN_RE = re.compile(
    r"(?:<\s*action\b[^>]*>|[\[\(]\s*action\s*[>\]\)])",
    flags=re.IGNORECASE | re.DOTALL
)

_ACTION_END_RE = re.compile(
    r"(?:<\s*/\s*action\s*>|[\[\(]\s*/\s*action\s*[\]\)])",
    flags=re.IGNORECASE | re.DOTALL
)

_THINK_RE = re.compile(r"<\s*think\s*>.*?<\s*/\s*think\s*>", flags=re.IGNORECASE | re.DOTALL)
STEP_RE = re.compile(r"<\s*step\s*>(.*?)<\s*/\s*step\s*>", re.IGNORECASE | re.DOTALL)
EXPERIENCE_RE = re.compile(r"<\s*experience\s*>(.*?)<\s*/\s*experience\s*>", re.IGNORECASE | re.DOTALL)


# =========================
# Exceptions
# =========================

class TokenLimitError(Exception):
    pass


class EarlyStopSignal(Exception):
    """用于在BFS中提前停止的信号"""
    pass


# =========================
# Data Structures
# =========================

class HistoryMemory:
    """管理历史记忆"""
    def __init__(self):
        self.data = []
    
    def reset(self):
        self.data = []
    
    def add(self, observation: str, action: str):
        self.data.append({'observation': observation, 'action': action})
    
    def fetch(self, history_length: int) -> Tuple[str, int]:
        """获取最近的history_length条历史"""
        recent = self.data[-history_length:]
        valid_len = len(recent)
        
        lines = []
        start_idx = len(self.data) - valid_len
        for j, rec in enumerate(recent):
            step_num = start_idx + j + 1
            obs = rec['observation']
            act = rec['action']
            lines.append(f"[Observation {step_num}: '{obs}', Action {step_num}: '{act}']")
        
        return "\n".join(lines), valid_len
    
    def copy(self):
        """创建副本"""
        new_memory = HistoryMemory()
        new_memory.data = self.data.copy()
        return new_memory


@dataclass
class Branch:
    """代表搜索树中的一个分支"""
    branch_id: str
    attempt_num: int
    depth: int
    parent_id: Optional[str]
    
    rollback_step: Optional[int]
    rollback_experience: Optional[str]
    rollback_prompt: Optional[str] = None  # The regret check prompt that created this branch
    rollback_model_output: Optional[str] = None  # The model's regret response
    
    action_sequence: List[str] = field(default_factory=list)
    observation_sequence: List[str] = field(default_factory=list)  # 存储每步的observation
    memory: Optional[HistoryMemory] = None  # 历史记忆
    
    status: str = "pending"
    current_step: int = 0
    total_reward: float = 0.0
    success: bool = False
    
    detailed_steps: List[Dict[str, Any]] = field(default_factory=list)
    children: List[str] = field(default_factory=list)
    
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    
    failure_reason: Optional[str] = None
    error: Optional[str] = None


# =========================
# Utilities
# =========================

def now_iso() -> str:
    return datetime.now().isoformat()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def dump_json(path: str, obj: Any) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def is_token_limit_error(msg: str) -> bool:
    m = msg.lower()
    return ("maximum context length" in m) or ("max_tokens" in m) or ("max_completion_tokens" in m)


def call_model(
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int
) -> str:
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        return resp.choices[0].message.content or ""
    except Exception as e:
        msg = str(e)
        if is_token_limit_error(msg):
            raise TokenLimitError(msg)
        return ""


def normalize_spaces(s: str) -> str:
    return " ".join((s or "").strip().split())


def extract_action(model_output: str) -> str:
    """从模型输出中提取动作"""
    if not model_output:
        return ""

    # 先移除 think 部分
    text = _THINK_RE.sub(" ", model_output).strip()

    # 寻找第一个出现的开始标记
    begin_m = _ACTION_BEGIN_RE.search(text)
    if not begin_m:
        return ""  # 必须有开始标记，否则认为无效

    start_pos = begin_m.end()

    # 从开始标记之后，寻找第一个出现的结束标记
    end_m = _ACTION_END_RE.search(text, start_pos)
    
    if end_m:
        # 只有同时找到开始和结束，才提取中间内容
        raw_action = text[start_pos:end_m.start()]
        return _normalize_action(raw_action)

    # 如果只有开始没有结束，返回空
    return ""


def _normalize_action(s: str) -> str:
    """标准化动作字符串"""
    if not s:
        return ""
    s = s.strip().lower()
    # 允许：字母数字、空格、下划线、短横线、单引号
    s = re.sub(r"[^a-z0-9 _\-']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_rollback_response(text: str) -> Tuple[Optional[int], Optional[str]]:
    """解析rollback响应，提取step和experience"""
    if not text:
        return None, None
    
    # 移除think部分
    t = _THINK_RE.sub("", text).strip()
    step_num = None
    experience = None
    
    m_step = STEP_RE.search(t)
    if m_step:
        ss = m_step.group(1).strip()
        mm = re.search(r"\d+", ss)
        if mm:
            step_num = int(mm.group())
    
    m_exp = EXPERIENCE_RE.search(t)
    if m_exp:
        experience = m_exp.group(1).strip()
    else:
        m_exp2 = re.search(r"<\s*experience\s*>(.*)$", t, flags=re.IGNORECASE | re.DOTALL)
        if m_exp2:
            experience = m_exp2.group(1).strip()
    
    return step_num, experience





def build_prompt(
    observation: str,
    admissible_actions: List[str],
    task_description: str,
    history_memory: HistoryMemory,
    is_first_step: bool,
    history_length: int = 5,
    experience: Optional[str] = None
) -> str:
    """构建prompt"""
    # 格式化可执行动作
    formatted_actions = "\n ".join(f"'{a}'" for a in admissible_actions if a != 'help')
    
    if is_first_step or history_length <= 0:
        # 第一步或无历史
        prompt = ALFWORLD_TEMPLATE_NO_HIS.format(
            current_observation=observation,
            admissible_actions=formatted_actions
        )
    else:
        # 包含历史
        memory_context, valid_len = history_memory.fetch(history_length)
        prompt = ALFWORLD_TEMPLATE.format(
            task_description=task_description,
            step_count=len(history_memory.data),
            history_length=valid_len,
            action_history=memory_context,
            current_step=len(history_memory.data) + 1,
            current_observation=observation,
            admissible_actions=formatted_actions
        )
    
    if experience:
        prompt += f"\n\n💡 Experience from previous attempt: {experience}"
    
    return prompt


def build_step_tagged_prompt(
    task_desc: str,
    memory: HistoryMemory
) -> str:
    """为rollback检查构建带STEP标记的prompt"""
    lines = []
    for idx, item in enumerate(memory.data, start=1):
        lines.append(f"🔷 [STEP {idx}] 🔷")
        lines.append(f"Observation: {item['observation']}")
        lines.append(f"Action: {item['action']}")
        lines.append("")
    
    return "\n".join(lines)


def calculate_next_regret_step(rollback_step: int) -> int:
    """计算下一次regret检查的步数
    
    规则：从rollback步数开始，首次在20步检查，之后每10步检查一次
    例如：
    - rollback到8步 -> 下次检查在20步
    - rollback到24步 -> 下次检查在30步 (24 + 10 - (24-20))
    """
    if rollback_step < 20:
        return 20
    else:
        # 计算距离上一个10的倍数还有多少步
        remainder = (rollback_step - 20) % 10
        if remainder == 0:
            return rollback_step + 10
        else:
            return rollback_step + (10 - remainder)


# =========================
# Core: Branch Execution
# =========================

def execute_branch(
    branch: Branch,
    task_info: Dict[str, Any],
    config: Dict[str, Any],
    group_dir: str,
    task_desc: str,
    attempt_counter: Dict[str, int]
) -> Tuple[Branch, List[Branch]]:
    """
    执行一个分支，直到成功/失败/达到最大步数
    返回: (updated_branch, new_branches_from_rollback)
    """
    game_file = task_info["game_file"]
    
    branch.status = "running"
    branch.start_time = now_iso()
    
    client = OpenAI(api_key=config["api_key"], base_url=config["base_url"])
    env = None
    
    new_branches: List[Branch] = []
    
    try:
        # 初始化环境
        request_infos = textworld.EnvInfos(
            won=True,
            admissible_commands=True,
        )
        
        expert = AlfredExpert(expert_type=AlfredExpertType.HANDCODED)
        env_id = textworld.gym.register_game(
            game_file,
            request_infos,
            max_episode_steps=config["max_steps"],
            wrappers=[AlfredDemangler(), expert]
        )
        
        env = textworld.gym.make(env_id)
        observation, infos = env.reset()
        
        done = False
        total_reward = 0.0
        
        # 初始化或恢复memory
        if branch.memory is None:
            branch.memory = HistoryMemory()
        
        # Replay action_sequence (恢复到rollback点)
        for step_idx, action in enumerate(branch.action_sequence, start=1):
            obs_before = observation
            
            observation, reward, done, infos = env.step(action)
            total_reward += float(reward)
            
            # 更新memory
            branch.memory.add(obs_before, action)
            
            branch.detailed_steps.append({
                "step": step_idx,
                "observation_before": obs_before,
                "prompt": None,  # Replayed step, no prompt available
                "model_output": None,  # Replayed step, no model output available
                "action": action,
                "reward": reward,
                "done": done,
                "observation_after": observation,
                "from_rollback": False
            })
            
            if done:
                break
        
        # 如果有rollback_step，从那一步开始重新决策
        if branch.rollback_step is not None:
            step_idx = branch.rollback_step
            obs_before = observation
            admissible_actions = infos['admissible_commands']
            
            # 构建prompt（包含experience）
            prompt = build_prompt(
                observation=obs_before,
                admissible_actions=admissible_actions,
                task_description=task_desc,
                history_memory=branch.memory,
                is_first_step=(len(branch.memory.data) == 0),
                history_length=5,
                experience=branch.rollback_experience
            )
            
            action_str = ""
            for call_try in range(1, 4):
                try:
                    response = call_model(
                        client, config["model"],
                        [{"role": "user", "content": prompt}],
                        config["temperature"], config["max_tokens"]
                    )
                    action_str = extract_action(response)
                    if action_str:
                        break
                except TokenLimitError:
                    branch.status = "failed"
                    branch.failure_reason = "token_limit"
                    branch.end_time = now_iso()
                    return branch, []
                except Exception as e:
                    if call_try == 3:
                        raise
                    time.sleep(1)
            
            if not action_str:
                branch.status = "failed"
                branch.failure_reason = "no_action_from_model"
                branch.end_time = now_iso()
                return branch, []
            
            observation, reward, done, infos = env.step(action_str)
            total_reward += float(reward)
            
            # 更新memory
            branch.memory.add(obs_before, action_str)
            
            branch.action_sequence.append(action_str)
            
            branch.detailed_steps.append({
                "step": step_idx,
                "observation_before": obs_before,
                "prompt": prompt,
                "model_output": response,
                "action": action_str,
                "reward": reward,
                "done": done,
                "observation_after": observation,
                "from_rollback": True,
                "rollback_experience": branch.rollback_experience
            })
            
            branch.current_step = step_idx
            
            if done:
                branch.success = infos.get('won', False)
        else:
            branch.current_step = len(branch.action_sequence)
            branch.total_reward = total_reward
        
        # 计算下一次regret检查的步数
        if branch.rollback_step is not None:
            next_regret_step = calculate_next_regret_step(branch.rollback_step)
        else:
            next_regret_step = 20  # 首次在20步检查
        
        # 主执行循环
        while (not done) and (branch.current_step < config["max_steps"]):
            # Periodic rollback检查
            if (
                branch.current_step >= next_regret_step and
                branch.current_step % 10 == 0 and  # 每10步检查一次
                branch.depth < config["max_depth"]
            ):
                try:
                    # 构建带标记的历史
                    tagged_history = build_step_tagged_prompt(task_desc, branch.memory)
                    
                    # 构建rollback检查prompt
                    rollback_prompt = tagged_history + "\n\n" + PERIODIC_ROLLBACK_CHECK_TEMPLATE.format(
                        task_description=task_desc,
                        completed_steps=branch.current_step,
                        total_steps=branch.current_step
                    )
                    
                    # 调用模型
                    rollback_response = ""
                    for rb_try in range(1, 4):
                        try:
                            rollback_response = call_model(
                                client, config["model"],
                                [{"role": "user", "content": rollback_prompt}],
                                config["temperature"], config["max_tokens"]
                            )
                            if rollback_response:
                                break
                        except TokenLimitError:
                            raise
                        except Exception as e:
                            if rb_try == 3:
                                raise
                            time.sleep(1)
                    
                    if rollback_response:
                        rb_step, rb_exp = parse_rollback_response(rollback_response)
                        
                        if rb_step and rb_exp and 1 <= rb_step < branch.current_step:
                            # 创建新分支
                            attempt_counter['count'] += 1
                            new_attempt_num = attempt_counter['count']
                            
                            # 复制memory到rollback点
                            new_memory = HistoryMemory()
                            new_memory.data = branch.memory.data[:rb_step-1].copy()
                            
                            new_branch = Branch(
                                branch_id=f"{branch.branch_id}.{len(branch.children)}",
                                attempt_num=new_attempt_num,
                                depth=branch.depth + 1,
                                parent_id=branch.branch_id,
                                rollback_step=rb_step,
                                rollback_experience=rb_exp,
                                rollback_prompt=rollback_prompt,
                                rollback_model_output=rollback_response,
                                action_sequence=branch.action_sequence[:rb_step-1].copy(),
                                observation_sequence=branch.observation_sequence[:rb_step-1].copy(),
                                memory=new_memory
                            )
                            
                            branch.children.append(new_branch.branch_id)
                            new_branches.append(new_branch)
                            
                            print(f"    🔄 Periodic rollback from step {branch.current_step} -> step {rb_step}")
                            print(f"    💡 Experience: {rb_exp[:100]}...")
                
                except TokenLimitError:
                    print(f"    ⚠️ Token limit during rollback check at step {branch.current_step}")
                    break
                except Exception as e:
                    print(f"    ⚠️ Error during rollback check: {e}")
                
                # 更新下一次regret步数
                next_regret_step = branch.current_step + 10
            
            # 正常执行一步
            next_step = branch.current_step + 1
            admissible_actions = infos['admissible_commands']
            
            prompt = build_prompt(
                observation=observation,
                admissible_actions=admissible_actions,
                task_description=task_desc,
                history_memory=branch.memory,
                is_first_step=(len(branch.memory.data) == 0),
                history_length=5,
                experience=None
            )
            
            action_str = ""
            for call_try in range(1, 4):
                try:
                    response = call_model(
                        client, config["model"],
                        [{"role": "user", "content": prompt}],
                        config["temperature"], config["max_tokens"]
                    )
                    action_str = extract_action(response)
                    if action_str:
                        break
                except TokenLimitError:
                    branch.status = "failed"
                    branch.failure_reason = "token_limit"
                    branch.end_time = now_iso()
                    return branch, new_branches
                except Exception as e:
                    if call_try == 3:
                        raise
                    time.sleep(1)
            
            if not action_str:
                branch.status = "failed"
                branch.failure_reason = "no_action_from_model"
                branch.end_time = now_iso()
                return branch, new_branches
            
            # 执行动作
            exec_ok = False
            last_exec_err = None
            for exec_try in range(1, 4):
                try:
                    obs_before = observation
                    observation, reward, done, infos = env.step(action_str)
                    total_reward += float(reward)
                    
                    # 更新memory
                    branch.memory.add(obs_before, action_str)
                    
                    branch.action_sequence.append(action_str)
                    branch.observation_sequence.append(obs_before)
                    branch.detailed_steps.append({
                        "step": next_step,
                        "observation_before": obs_before,
                        "prompt": prompt,
                        "model_output": response,
                        "action": action_str,
                        "reward": reward,
                        "done": done,
                        "observation_after": observation,
                        "from_rollback": False
                    })
                    
                    branch.current_step = next_step
                    exec_ok = True
                    break
                except Exception as e:
                    last_exec_err = str(e)
                    if exec_try < 3:
                        time.sleep(0.5)
            
            if not exec_ok:
                branch.status = "failed"
                branch.failure_reason = "env_step_error"
                branch.error = last_exec_err
                branch.end_time = now_iso()
                return branch, new_branches
            
            if done:
                branch.success = infos.get('won', False)
                break
            
            time.sleep(0.01)
        
        # 执行完成
        branch.status = "success" if branch.success else "failed"
        branch.total_reward = total_reward
        branch.end_time = now_iso()
        
        # Failure rollback（如果达到50步且未成功，且未达到最大深度）
        if (not branch.success) and branch.current_step >= 50 and branch.depth < config["max_depth"]:
            try:
                # 构建带标记的历史
                tagged_history = build_step_tagged_prompt(task_desc, branch.memory)
                
                # 构建failure rollback检查prompt
                failure_prompt = tagged_history + "\n\n" + FAILURE_ROLLBACK_CHECK_TEMPLATE.format(
                    task_description=task_desc,
                    total_steps=branch.current_step
                )
                
                # 调用模型
                rollback_response = ""
                for rb_try in range(1, 4):
                    try:
                        rollback_response = call_model(
                            client, config["model"],
                            [{"role": "user", "content": failure_prompt}],
                            config["temperature"], config["max_tokens"]
                        )
                        if rollback_response:
                            break
                    except TokenLimitError:
                        print(f"    ⚠️ Token limit during failure rollback")
                        break
                    except Exception as e:
                        if rb_try == 3:
                            raise
                        time.sleep(1)
                
                if rollback_response:
                    rb_step, rb_exp = parse_rollback_response(rollback_response)
                    
                    if rb_step and rb_exp and 1 <= rb_step < branch.current_step:
                        # 创建新分支
                        attempt_counter['count'] += 1
                        new_attempt_num = attempt_counter['count']
                        
                        # 复制memory到rollback点
                        new_memory = HistoryMemory()
                        new_memory.data = branch.memory.data[:rb_step-1].copy()
                        
                        new_branch = Branch(
                            branch_id=f"{branch.branch_id}.{len(branch.children)}",
                            attempt_num=new_attempt_num,
                            depth=branch.depth + 1,
                            parent_id=branch.branch_id,
                            rollback_step=rb_step,
                            rollback_experience=rb_exp,
                            rollback_prompt=failure_prompt,
                            rollback_model_output=rollback_response,
                            action_sequence=branch.action_sequence[:rb_step-1].copy(),
                            observation_sequence=branch.observation_sequence[:rb_step-1].copy(),
                            memory=new_memory
                        )
                        
                        branch.children.append(new_branch.branch_id)
                        new_branches.append(new_branch)
                        
                        print(f"    🔄 Failure rollback from step {branch.current_step} -> step {rb_step}")
                        print(f"    💡 Experience: {rb_exp[:100]}...")
            
            except Exception as e:
                print(f"    ⚠️ Error during failure rollback: {e}")
        
        return branch, new_branches
        
    except Exception as e:
        branch.status = "failed"
        branch.failure_reason = "exception"
        branch.error = str(e)
        branch.end_time = now_iso()
        print(f"  ❌ Branch {branch.branch_id} exception: {e}")
        return branch, []
        
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


# =========================
# Core: Group Tree Search
# =========================

def execute_group_tree_search(
    task_info: Dict[str, Any],
    group_num: int,
    config: Dict[str, Any],
    output_dir: str
) -> Dict[str, Any]:
    """
    对单个group执行树搜索
    
    早停机制：
    - 如果第一次attempt（根分支）成功，立即返回并设置first_try_success标志
    - 如果成功分支数量达到3个，立即停止BFS
    - 如果任何其他attempt成功，继续正常执行BFS直到完成
    """
    game_file = task_info["game_file"]
    trial_id = task_info["trial_id"]
    
    group_dir = os.path.join(output_dir, trial_id, f"group{group_num}")
    ensure_dir(group_dir)
    
    print("\n" + "=" * 70)
    print(f"Trial {trial_id} Group {group_num} - Tree Search (Training Collection)")
    print("=" * 70)
    
    # 初始化环境获取任务描述
    request_infos = textworld.EnvInfos(won=True, admissible_commands=True)
    expert = AlfredExpert(expert_type=AlfredExpertType.HANDCODED)
    env_id = textworld.gym.register_game(
        game_file,
        request_infos,
        max_episode_steps=config["max_steps"],
        wrappers=[AlfredDemangler(), expert]
    )
    env = textworld.gym.make(env_id)
    obs, infos = env.reset()
    
    # 提取任务描述
    task_desc = ""
    task_start = obs.find('Your task is to: ')
    if task_start != -1:
        task_desc = obs[task_start + len('Your task is to: '):].strip()
    
    env.close()
    
    attempt_counter = {'count': 1}
    
    # 创建根分支
    root_branch = Branch(
        branch_id="0",
        attempt_num=1,
        depth=1,
        parent_id=None,
        rollback_step=None,
        rollback_experience=None,
        memory=HistoryMemory()
    )
    
    all_branches: Dict[str, Branch] = {"0": root_branch}
    queue: Deque[str] = deque(["0"])
    
    success_branches: List[Branch] = []
    first_success_attempt: Optional[int] = None
    first_try_success = False
    
    # BFS执行
    while queue:
        branch_id = queue.popleft()
        branch = all_branches[branch_id]
        
        if branch.status != "pending":
            continue
        
        print(f"\n🌳 Executing Branch {branch_id} (Attempt {branch.attempt_num}, Depth {branch.depth}, Step {branch.current_step})")
        
        # 执行分支
        updated_branch, new_branches = execute_branch(
            branch, task_info, config, group_dir,
            task_desc, attempt_counter
        )
        
        all_branches[branch_id] = updated_branch
        
        # 保存分支结果
        attempt_file = os.path.join(group_dir, f"attempt_{updated_branch.attempt_num}.json")
        branch_data = {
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
        dump_json(attempt_file, branch_data)
        
        # 检查是否成功
        if updated_branch.success:
            success_branches.append(updated_branch)
            if first_success_attempt is None:
                first_success_attempt = updated_branch.attempt_num
            
            # 早停检查
            if updated_branch.attempt_num == 1:
                # 第一次尝试就成功
                first_try_success = True
                print(f"  ✅ First attempt succeeded! Stopping BFS for this group.")
                break
            elif len(success_branches) >= 3:
                # 成功分支达到3个
                print(f"  ✅ Reached 3 successful branches! Stopping BFS for this group.")
                break
            else:
                print(f"  ✅ Branch {branch_id} succeeded (total success: {len(success_branches)})")
        else:
            print(f"  ❌ Branch {branch_id} failed")
        
        # 添加新分支到队列
        for new_branch in new_branches:
            all_branches[new_branch.branch_id] = new_branch
            queue.append(new_branch.branch_id)
        
        # 限制总分支数
        if len(all_branches) >= config.get("max_branches", 100):
            print(f"  ⚠️ Reached max branches limit ({config.get('max_branches', 100)})")
            break
    
    # 生成总结
    summary = {
        "game_file": game_file,
        "trial_id": trial_id,
        "group_num": group_num,
        "success": len(success_branches) > 0,
        "success_count": len(success_branches),
        "success_attempt_nums": [b.attempt_num for b in success_branches],
        "success_branch_ids": [b.branch_id for b in success_branches],
        "first_success_attempt_num": first_success_attempt,
        "first_try_success": first_try_success,
        "total_attempts": len(all_branches),
        "timestamp": now_iso(),
        "attempts": {}
    }
    
    for bid, branch in all_branches.items():
        summary["attempts"][str(branch.attempt_num)] = {
            "branch_id": branch.branch_id,
            "depth": branch.depth,
            "status": branch.status,
            "steps": branch.current_step,
            "success": branch.success,
            "children": branch.children
        }
    
    summary_file = os.path.join(group_dir, "group_summary.json")
    dump_json(summary_file, summary)
    
    return summary


# =========================
# Task Runner
# =========================

def execute_group_wrapper(
    task_info: Dict[str, Any],
    group_num: int,
    config: Dict[str, Any],
    output_dir: str
) -> Dict[str, Any]:
    """包装函数，用于并行执行单个group"""
    try:
        result = execute_group_tree_search(task_info, group_num, config, output_dir)
        return result
    except Exception as e:
        game_file = task_info["game_file"]
        trial_id = task_info["trial_id"]
        print(f"\n❌ Trial {trial_id} Group {group_num} EXCEPTION: {e}")
        traceback.print_exc()
        return {
            "game_file": game_file,
            "trial_id": trial_id,
            "group_num": group_num,
            "success": False,
            "error": str(e)
        }


# =========================
# Batch Orchestration
# =========================

def load_alfworld_config(config_path: str) -> dict:
    """加载ALFWorld配置"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_train_game_files(alfworld_config: dict) -> List[str]:
    """获取训练集的游戏文件列表"""
    from agent_system.environments.env_package.alfworld.alfworld.agents.environment.alfred_tw_env import AlfredTWEnv
    
    env = AlfredTWEnv(alfworld_config, train_eval='train')
    game_files = env.game_files
    # AlfredTWEnv doesn't have a close() method, no cleanup needed
    
    return game_files


def batch_collect_data(args) -> None:
    ensure_dir(args.output_dir)
    
    # 加载ALFWorld配置
    alfworld_config = load_alfworld_config(args.alfworld_config)
    
    # 获取训练集游戏文件
    game_files = get_train_game_files(alfworld_config)
    
    if args.max_tasks:
        game_files = game_files[:args.max_tasks]
    
    config = {
        "model": args.model,
        "base_url": args.base_url,
        "api_key": args.api_key or os.getenv("OPENAI_API_KEY", "EMPTY"),
        "temperature": args.temperature,
        "max_tokens": args.max_gen_tokens,
        
        "max_steps": args.max_steps,
        
        "num_groups": args.num_groups,
        "max_depth": 3,
        "max_branches": args.max_branches,
    }
    
    print("=" * 90)
    print("ALFWorld - Tree-based Rollback Search (Training Data Collection)")
    print("=" * 90)
    print(f"Model: {config['model']}")
    print(f"Base URL: {config['base_url']}")
    print(f"Max steps: {config['max_steps']}")
    print(f"Groups per trial: {config['num_groups']}")
    print(f"Rollback strategy: First at 20 steps, then every 10 steps")
    print(f"Max tree depth: {config['max_depth']}")
    print(f"Max branches per group: {config['max_branches']}")
    print(f"Workers: {args.workers}")
    print(f"Output dir: {args.output_dir}")
    print(f"Total trials: {len(game_files)}")
    print("\n早停策略（仅在 trial 内部）：")
    print("  - 第一次attempt成功 → 停止当前trial的当前group的BFS + 跳过该trial的后续groups")
    print("  - 成功分支数≥3个 → 停止当前trial的当前group的BFS + 跳过该trial的后续groups")
    print("  - 其他trials不受影响，独立执行")
    print("=" * 90)
    
    # 构建任务列表 - 每个 trial 有唯一的 trial_id
    tasks_to_run = []
    for gf in game_files:
        # 使用完整路径的最后两级作为唯一标识符
        # 例如: pick_and_place_simple-Egg-None-Fridge-7/trial_T20190919_044140_870607
        task_name = Path(gf).parent.parent.name
        trial_name = Path(gf).parent.name
        trial_id = f"{task_name}/{trial_name}"
        
        tasks_to_run.append({
            "game_file": gf,
            "trial_id": trial_id
        })
    
    num_groups = config['num_groups']
    
    # 构建任务队列：按group编号组织
    job_queue: List[Tuple[Dict[str, Any], int]] = []
    for group_num in range(1, num_groups + 1):
        for task_info in tasks_to_run:
            job_queue.append((task_info, group_num))
    
    total_jobs = len(job_queue)
    print(f"总 group jobs: {total_jobs} (= {len(tasks_to_run)} trials x {num_groups} groups)")
    print(f"执行顺序：先所有trial的group1，再group2，以此类推")
    
    # 存储所有group结果 - 按 trial_id 组织
    trial_group_results: Dict[str, List[Dict[str, Any]]] = {}
    
    # 记录已成功的trials（用于early-stop）- 按 trial_id
    successful_trials: set = set()
    
    # 并行执行groups
    completed_jobs = 0
    skipped_jobs = 0
    in_flight = {}
    next_idx = 0
    
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        # 填充初始任务
        while next_idx < total_jobs and len(in_flight) < args.workers:
            task_info, group_num = job_queue[next_idx]
            trial_id = task_info["trial_id"]
            
            if trial_id in successful_trials:
                skipped_jobs += 1
                next_idx += 1
                continue
            
            future = executor.submit(execute_group_wrapper, task_info, group_num, config, args.output_dir)
            in_flight[future] = (task_info, group_num)
            next_idx += 1
        
        # 处理完成的任务并提交新任务
        while in_flight:
            done, _ = as_completed(in_flight), None
            
            for future in done:
                task_info, group_num = in_flight.pop(future)
                trial_id = task_info["trial_id"]
                
                try:
                    result = future.result()
                    
                    # 保存结果
                    if trial_id not in trial_group_results:
                        trial_group_results[trial_id] = []
                    trial_group_results[trial_id].append(result)
                    
                    completed_jobs += 1
                    
                    # 检查早停 - 只影响当前 trial
                    if result.get("first_try_success") or result.get("success_count", 0) >= 3:
                        successful_trials.add(trial_id)
                        print(f"\n✅ Trial {trial_id} achieved early-stop condition, skipping remaining groups for this trial")
                    
                    print(f"\n进度: {completed_jobs + skipped_jobs}/{total_jobs} (completed: {completed_jobs}, skipped: {skipped_jobs})")
                
                except Exception as e:
                    print(f"\n❌ Exception for trial {trial_id} group {group_num}: {e}")
                    traceback.print_exc()
                
                # 提交新任务
                while next_idx < total_jobs and len(in_flight) < args.workers:
                    task_info, group_num = job_queue[next_idx]
                    trial_id = task_info["trial_id"]
                    
                    if trial_id in successful_trials:
                        skipped_jobs += 1
                        next_idx += 1
                        continue
                    
                    future = executor.submit(execute_group_wrapper, task_info, group_num, config, args.output_dir)
                    in_flight[future] = (task_info, group_num)
                    next_idx += 1
                
                break
    
    # 生成每个trial的总结
    results: List[Dict[str, Any]] = []
    for trial_id, group_results in trial_group_results.items():
        success_groups = [r["group_num"] for r in group_results if r.get("success")]
        first_try_groups = [r["group_num"] for r in group_results if r.get("first_try_success")]
        
        trial_summary = {
            "trial_id": trial_id,
            "game_file": group_results[0]["game_file"] if group_results else None,
            "num_groups": num_groups,
            "success_groups": success_groups,
            "success_count": len(success_groups),
            "first_try_success_groups": first_try_groups,
            "timestamp": now_iso(),
            "group_results": group_results
        }
        
        trial_dir = os.path.join(args.output_dir, trial_id)
        trial_summary_file = os.path.join(trial_dir, "trial_summary.json")
        dump_json(trial_summary_file, trial_summary)
        
        results.append(trial_summary)
        
        status = "✅" if len(success_groups) > 0 else "❌"
        print(f"{status} Trial {trial_id} summary: {len(success_groups)}/{len(group_results)} groups succeeded")
    
    # 总结
    total_trials = len(results)
    successful_trials_count = sum(1 for r in results if r.get("success_count", 0) > 0)
    first_try_trials = sum(1 for r in results if len(r.get("first_try_success_groups", [])) > 0)
    total_groups_executed = sum(len(r.get("group_results", [])) for r in results)
    total_successful_groups = sum(r.get("success_count", 0) for r in results)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_summary = {
        "timestamp": timestamp,
        "config": config,
        "total_trials": total_trials,
        "total_groups_executed": total_groups_executed,
        "total_groups_skipped": skipped_jobs,
        "successful_trials": successful_trials_count,
        "first_try_success_trials": first_try_trials,
        "successful_groups": total_successful_groups,
        "trial_success_rate": (successful_trials_count / total_trials) if total_trials else 0.0,
        "group_success_rate": (total_successful_groups / total_groups_executed) if total_groups_executed else 0.0,
        "results": results
    }
    
    summary_file = os.path.join(args.output_dir, f"final_summary_{timestamp}.json")
    dump_json(summary_file, final_summary)
    
    print("\n" + "=" * 90)
    print("ALL DONE")
    print("=" * 90)
    print(f"Total trials: {total_trials}")
    print(f"Trials with success: {successful_trials_count} ({(successful_trials_count/total_trials*100):.1f}%)" if total_trials else "Success: 0")
    print(f"Trials with first-try success: {first_try_trials}")
    print(f"Total groups executed: {total_groups_executed}")
    print(f"Total groups skipped: {skipped_jobs}")
    print(f"Successful groups: {total_successful_groups} ({(total_successful_groups/total_groups_executed*100):.1f}%)" if total_groups_executed else "Success: 0")
    print(f"\nSummary saved: {summary_file}")



# =========================
# Args
# =========================

def parse_args():
    parser = argparse.ArgumentParser(description="ALFWorld - Tree-based Rollback Search (Training Data Collection)")
    
    # ALFWorld config
    parser.add_argument("--alfworld-config", type=str,
                        default="agent_system/environments/env_package/alfworld/configs/config_tw.yaml",
                        help="Path to ALFWorld config file")
    parser.add_argument("--max-tasks", type=int, help="最多测试的任务数量")
    
    # env
    parser.add_argument("--max-steps", type=int, default=50, help="每个分支最大执行步数")
    
    # model
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct", help="模型名称")
    parser.add_argument("--base-url", type=str, default="http://localhost:8000/v1", help="模型 API 地址")
    parser.add_argument("--api-key", type=str, default="EMPTY", help="API 密钥")
    parser.add_argument("--temperature", type=float, default=0.7, help="生成温度")
    parser.add_argument("--max-gen-tokens", type=int, default=2048, help="最大生成 token 数")
    
    # tree search
    parser.add_argument("--num-groups", type=int, default=8, help="每个任务的group数量")
    parser.add_argument("--max-branches", type=int, default=100, help="每个group的最大分支数")
    
    # parallel
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 4), help="并行 worker 数量")
    
    # output
    parser.add_argument("--output-dir", type=str, default="results/tree_rollback_alfworld_training", help="结果输出目录")
    
    return parser.parse_args()


def main():
    args = parse_args()
    batch_collect_data(args)


if __name__ == "__main__":
    main()