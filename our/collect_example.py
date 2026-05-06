#!/usr/bin/env python3
"""
Script to collect training data from rollback ALFWorld results.
Generates message pairs (user/assistant) and saves to parquet format.
"""

import json
import os
import random
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
import argparse
from datasets import Dataset
from tqdm import tqdm


def remove_experience_from_prompt(prompt: str) -> str:
    """
    Remove the '💡 Experience from previous attempt' section from the prompt.
    """
    # Find the pattern and remove everything from it to the end
    pattern = r"\n\n💡 Experience from previous attempt:.*$"
    cleaned_prompt = re.sub(pattern, "", prompt, flags=re.DOTALL)
    return cleaned_prompt


def restore_detailed_steps(attempt_data: dict, all_attempts: Dict[str, dict]) -> List[dict]:
    """
    Restore complete detailed_steps by filling in missing prompts/model_outputs from parent attempts.
    
    Args:
        attempt_data: Current attempt data
        all_attempts: Dictionary mapping attempt IDs to their data
    
    Returns:
        List of complete detailed steps
    """
    rollback_step = attempt_data.get("rollback_step")
    if rollback_step is None:
        # No rollback, return as is
        return attempt_data.get("detailed_steps", [])
    
    detailed_steps = attempt_data.get("detailed_steps", [])
    parent_id = attempt_data.get("parent_id")
    
    # Find steps that need restoration (before rollback_step)
    for step_data in detailed_steps:
        step_num = step_data.get("step", 0)
        
        # If this step is before rollback and has missing data
        if step_num <= rollback_step and (not step_data.get("prompt") or not step_data.get("model_output")):
            # Try to restore from parent
            if parent_id and parent_id in all_attempts:
                parent_steps = all_attempts[parent_id].get("detailed_steps", [])
                # Find matching step in parent
                for parent_step in parent_steps:
                    if parent_step.get("step") == step_num:
                        if not step_data.get("prompt"):
                            step_data["prompt"] = parent_step.get("prompt")
                        if not step_data.get("model_output"):
                            step_data["model_output"] = parent_step.get("model_output")
                        break
                
                # If still missing, try parent's parent recursively
                if not step_data.get("prompt") or not step_data.get("model_output"):
                    parent_parent_id = all_attempts[parent_id].get("parent_id")
                    if parent_parent_id and parent_parent_id in all_attempts:
                        parent_parent_steps = all_attempts[parent_parent_id].get("detailed_steps", [])
                        for pp_step in parent_parent_steps:
                            if pp_step.get("step") == step_num:
                                if not step_data.get("prompt"):
                                    step_data["prompt"] = pp_step.get("prompt")
                                if not step_data.get("model_output"):
                                    step_data["model_output"] = pp_step.get("model_output")
                                break
    
    return detailed_steps


def collect_first_try_success_data(attempt_data: dict, sample_rate: float = 0.3) -> List[Dict[str, Any]]:
    """
    Collect data from first-try successful tasks.
    Sample 30% of detailed steps.
    """
    samples = []
    detailed_steps = attempt_data.get("detailed_steps", [])
    
    # Sample steps
    num_samples = max(1, int(len(detailed_steps) * sample_rate))
    sampled_steps = random.sample(detailed_steps, num_samples)
    
    for step in sampled_steps:
        prompt = step.get("prompt")
        model_output = step.get("model_output")
        
        if prompt and model_output:
            samples.append({
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": model_output}
                ]
            })
    
    return samples


def collect_non_first_try_success_data(
    attempt_data: dict,
    all_attempts: Dict[str, dict],
    sample_rate: float = 0.1
) -> List[Dict[str, Any]]:
    """
    Collect data from non-first-try successful tasks.
    - Collect rollback data (with experience removed from prompt)
    - Sample 10% of trajectory data (excluding rollback step)
    """
    samples = []
    rollback_step = attempt_data.get("rollback_step")
    
    # Restore complete detailed steps
    detailed_steps = restore_detailed_steps(attempt_data, all_attempts)
    
    # 1. Collect rollback data
    if rollback_step is not None:
        rollback_prompt = attempt_data.get("rollback_prompt")
        rollback_model_output = attempt_data.get("rollback_model_output")
        
        if rollback_prompt and rollback_model_output:
            # Remove experience section from prompt
            cleaned_prompt = remove_experience_from_prompt(rollback_prompt)
            
            samples.append({
                "messages": [
                    {"role": "user", "content": cleaned_prompt},
                    {"role": "assistant", "content": rollback_model_output}
                ]
            })
    
    # 2. Sample 10% of trajectory data (excluding rollback step)
    valid_steps = []
    for step in detailed_steps:
        step_num = step.get("step", 0)
        prompt = step.get("prompt")
        model_output = step.get("model_output")
        
        # Exclude rollback step and steps without data
        if step_num != rollback_step and prompt and model_output:
            valid_steps.append(step)
    
    if valid_steps:
        num_samples = max(1, int(len(valid_steps) * sample_rate))
        sampled_steps = random.sample(valid_steps, min(num_samples, len(valid_steps)))
        
        for step in sampled_steps:
            samples.append({
                "messages": [
                    {"role": "user", "content": step["prompt"]},
                    {"role": "assistant", "content": step["model_output"]}
                ]
            })
    
    return samples


def collect_failed_task_data(
    trial_path: Path,
    all_attempts: Dict[str, dict],
    sample_rate: float = 0.1
) -> List[Dict[str, Any]]:
    """
    Collect data from failed tasks.
    - Randomly pick one group
    - Select 2 attempts from that group
    - Collect rollback data + 10% trajectory data
    """
    samples = []
    
    # Find all groups
    group_dirs = sorted([d for d in trial_path.iterdir() if d.is_dir() and d.name.startswith("group")])
    
    if not group_dirs:
        return samples
    
    # Randomly select one group
    selected_group = random.choice(group_dirs)
    
    # Find all attempts in this group
    attempt_files = sorted([f for f in selected_group.iterdir() if f.name.startswith("attempt_") and f.suffix == ".json"])
    
    if not attempt_files:
        return samples
    
    # Select up to 2 attempts
    selected_attempts = random.sample(attempt_files, min(2, len(attempt_files)))
    
    for attempt_file in selected_attempts:
        try:
            with open(attempt_file, 'r') as f:
                attempt_data = json.load(f)
            
            # Collect rollback data
            rollback_step = attempt_data.get("rollback_step")
            if rollback_step is not None:
                rollback_prompt = attempt_data.get("rollback_prompt")
                rollback_model_output = attempt_data.get("rollback_model_output")
                
                if rollback_prompt and rollback_model_output:
                    cleaned_prompt = remove_experience_from_prompt(rollback_prompt)
                    samples.append({
                        "messages": [
                            {"role": "user", "content": cleaned_prompt},
                            {"role": "assistant", "content": rollback_model_output}
                        ]
                    })
            
            # Collect 10% trajectory data
            detailed_steps = restore_detailed_steps(attempt_data, all_attempts)
            valid_steps = []
            
            for step in detailed_steps:
                step_num = step.get("step", 0)
                prompt = step.get("prompt")
                model_output = step.get("model_output")
                
                if step_num != rollback_step and prompt and model_output:
                    valid_steps.append(step)
            
            if valid_steps:
                num_samples = max(1, int(len(valid_steps) * sample_rate))
                sampled_steps = random.sample(valid_steps, min(num_samples, len(valid_steps)))
                
                for step in sampled_steps:
                    samples.append({
                        "messages": [
                            {"role": "user", "content": step["prompt"]},
                            {"role": "assistant", "content": step["model_output"]}
                        ]
                    })
        
        except Exception as e:
            print(f"Error processing {attempt_file}: {e}")
            continue
    
    return samples


def load_all_attempts_in_trial(trial_path: Path) -> Dict[str, dict]:
    """
    Load all attempts in a trial into a dictionary for easy lookup.
    Key: branch_id, Value: attempt data
    """
    all_attempts = {}
    
    for group_dir in trial_path.iterdir():
        if not group_dir.is_dir() or not group_dir.name.startswith("group"):
            continue
        
        for attempt_file in group_dir.iterdir():
            if not attempt_file.name.startswith("attempt_") or attempt_file.suffix != ".json":
                continue
            
            try:
                with open(attempt_file, 'r') as f:
                    attempt_data = json.load(f)
                    branch_id = attempt_data.get("branch_id")
                    if branch_id:
                        all_attempts[branch_id] = attempt_data
            except Exception as e:
                print(f"Error loading {attempt_file}: {e}")
                continue
    
    return all_attempts


def determine_trial_status(trial_path: Path) -> tuple[str, Optional[dict]]:
    """
    Determine the status of a trial.
    Returns: (status, successful_attempt_data)
    Status can be: "first_try_success", "non_first_try_success", "failed"
    """
    # Check for trial_summary.json
    trial_summary_path = trial_path / "trial_summary.json"
    if trial_summary_path.exists():
        try:
            with open(trial_summary_path, 'r') as f:
                summary = json.load(f)
            
            # Read success_groups and first_try_success_groups
            success_groups = summary.get("success_groups", [])
            first_try_success_groups = summary.get("first_try_success_groups", [])
            
            # If there are successful groups
            if success_groups:
                # Determine if it's first try success
                is_first_try_success = len(first_try_success_groups) > 0
                
                # Find the successful attempt from successful groups
                successful_attempt_data = None
                for group_num in success_groups:
                    group_dir = trial_path / f"group{group_num}"
                    if not group_dir.exists():
                        continue
                    
                    # Find successful attempt in this group
                    for attempt_file in group_dir.iterdir():
                        if attempt_file.name.startswith("attempt_") and attempt_file.suffix == ".json":
                            try:
                                with open(attempt_file, 'r') as f:
                                    attempt_data = json.load(f)
                                    if attempt_data.get("success"):
                                        successful_attempt_data = attempt_data
                                        break
                            except:
                                continue
                    
                    if successful_attempt_data:
                        break
                
                if successful_attempt_data:
                    if is_first_try_success:
                        return "first_try_success", successful_attempt_data
                    else:
                        return "non_first_try_success", successful_attempt_data
            
            return "failed", None
        
        except Exception as e:
            print(f"Error reading trial summary for {trial_path}: {e}")
    
    # Fallback: check group summaries
    has_success = False
    first_try_success = False
    successful_attempt_data = None
    
    for group_dir in sorted(trial_path.iterdir()):
        if not group_dir.is_dir() or not group_dir.name.startswith("group"):
            continue
        
        group_summary_path = group_dir / "group_summary.json"
        if not group_summary_path.exists():
            # Skip this group if group_summary.json doesn't exist
            continue
        
        try:
            with open(group_summary_path, 'r') as f:
                group_summary = json.load(f)
            
            if group_summary.get("success"):
                has_success = True
                
                # Check if this group has first_try_success flag
                if group_summary.get("first_try_success", False):
                    first_try_success = True
                
                # Find successful attempt
                for attempt_file in group_dir.iterdir():
                    if attempt_file.name.startswith("attempt_") and attempt_file.suffix == ".json":
                        try:
                            with open(attempt_file, 'r') as f:
                                attempt_data = json.load(f)
                                if attempt_data.get("success"):
                                    successful_attempt_data = attempt_data
                                    break
                        except:
                            continue
                
                break
        
        except Exception as e:
            print(f"Error reading group summary for {group_dir}: {e}")
            continue
    
    if has_success:
        if first_try_success:
            return "first_try_success", successful_attempt_data
        else:
            return "non_first_try_success", successful_attempt_data
    
    return "failed", None


def collect_data_from_directory(
    data_dir: str,
    first_try_sample_rate: float = 0.3,
    trajectory_sample_rate: float = 0.1,
    output_file: str = "training_data.parquet"
) -> None:
    """
    Main function to collect training data from rollback results.
    """
    data_path = Path(data_dir)
    all_samples = []
    
    stats = {
        "first_try_success": 0,
        "non_first_try_success": 0,
        "failed": 0,
        "total_samples": 0
    }
    
    # Find all trial directories
    trial_dirs = []
    for task_dir in data_path.iterdir():
        if not task_dir.is_dir():
            continue
        
        for trial_dir in task_dir.iterdir():
            if trial_dir.is_dir() and trial_dir.name.startswith("trial_"):
                trial_dirs.append(trial_dir)
    
    print(f"Found {len(trial_dirs)} trials to process")
    
    # Process each trial
    for trial_path in tqdm(trial_dirs, desc="Processing trials"):
        try:
            # Determine trial status
            status, successful_attempt = determine_trial_status(trial_path)
            stats[status] += 1
            
            # Load all attempts for this trial
            all_attempts = load_all_attempts_in_trial(trial_path)
            
            # Collect data based on status
            if status == "first_try_success" and successful_attempt:
                samples = collect_first_try_success_data(successful_attempt, first_try_sample_rate)
                all_samples.extend(samples)
            
            elif status == "non_first_try_success" and successful_attempt:
                samples = collect_non_first_try_success_data(
                    successful_attempt,
                    all_attempts,
                    trajectory_sample_rate
                )
                all_samples.extend(samples)
            
            elif status == "failed":
                samples = collect_failed_task_data(trial_path, all_attempts, trajectory_sample_rate)
                all_samples.extend(samples)
        
        except Exception as e:
            print(f"Error processing trial {trial_path}: {e}")
            continue
    
    stats["total_samples"] = len(all_samples)
    
    # Print statistics
    print("\n" + "="*60)
    print("Data Collection Statistics:")
    print("="*60)
    print(f"First-try successful trials: {stats['first_try_success']}")
    print(f"Non-first-try successful trials: {stats['non_first_try_success']}")
    print(f"Failed trials: {stats['failed']}")
    print(f"Total samples collected: {stats['total_samples']}")
    print("="*60)
    
    # Save to parquet
    if all_samples:
        dataset = Dataset.from_list(all_samples)
        dataset.to_parquet(output_file)
        print(f"\nData saved to {output_file}")
        print(f"Dataset size: {len(dataset)} samples")
    else:
        print("\nNo samples collected!")


def main():
    parser = argparse.ArgumentParser(description="Collect training data from rollback ALFWorld results")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="training_data/alfworld/rollback/qwen2.5_7b_iwm_grpo",
        help="Directory containing rollback results"
    )
    parser.add_argument(
        "--first-try-sample-rate",
        type=float,
        default=0.25,
        help="Sampling rate for first-try successful tasks (default: 0.3)"
    )
    parser.add_argument(
        "--trajectory-sample-rate",
        type=float,
        default=0.1,
        help="Sampling rate for trajectory data (default: 0.1)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="training_data/alfworld/rollback_data/qwen2.5_7b_iwm_grpo.parquet",
        help="Output parquet file path (default: training_data.parquet)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    
    # Collect data
    collect_data_from_directory(
        data_dir=args.data_dir,
        first_try_sample_rate=args.first_try_sample_rate,
        trajectory_sample_rate=args.trajectory_sample_rate,
        output_file=args.output
    )


if __name__ == "__main__":
    main()