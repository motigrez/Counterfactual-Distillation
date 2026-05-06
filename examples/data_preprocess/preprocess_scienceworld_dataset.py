# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import json
import os

try:
    import datasets
except ImportError as exc:
    raise ImportError(
        "preprocess_scienceworld_dataset.py requires the `datasets` package to write parquet files. "
        "Please install it in the training environment."
    ) from exc

from verl.utils.hdfs_io import copy, makedirs


def _build_placeholder_rows(size: int, split: str, prompt: str):
    data_source = f"scienceworld_{split}"
    rows = []
    for idx in range(size):
        rows.append(
            {
                "data_source": data_source,
                "prompt": [
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                "ability": "agent",
                "extra_info": {
                    "split": split,
                    "index": idx,
                },
            }
        )
    return rows


def _build_fixed_rows(records, split: str, prompt: str, simplification_str: str):
    rows = []
    data_source = f"scienceworld_{split}"

    for idx, record in enumerate(records):
        env_kwargs = {
            "task_id": record["task_id"],
            "task_name": record["task_name"],
            "variation": record["variation"],
            "data_source": data_source,
            "simplification_str": simplification_str,
            "split": split,
        }

        rows.append(
            {
                "data_source": data_source,
                "prompt": [
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                "ability": "agent",
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "task_id": record["task_id"],
                    "task_name": record["task_name"],
                    "variation": record["variation"],
                    "gold_path": record.get("gold_path", []),
                },
                "env_kwargs": env_kwargs,
            }
        )

    return rows


def _write_parquet(rows, output_path: str):
    dataset = datasets.Dataset.from_list(rows)
    dataset.to_parquet(output_path)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare ScienceWorld parquet files for verl-agent. "
            "`env_pool` mode creates placeholder rows while the environment samples from dataset.json; "
            "`env_kwargs` mode writes one row per task variation with explicit env_kwargs."
        )
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to ScienceWorld dataset.json containing `train` and `test` splits.",
    )
    parser.add_argument(
        "--local_dir",
        default="~/data/scienceworld_processed",
        help="Local directory where train.parquet and test.parquet will be written.",
    )
    parser.add_argument(
        "--hdfs_dir",
        default=None,
        help="Optional HDFS directory to copy the processed parquet files to.",
    )
    parser.add_argument(
        "--sampling_mode",
        choices=["env_pool", "env_kwargs"],
        default="env_pool",
        help="How ScienceWorld tasks are selected at runtime.",
    )
    parser.add_argument(
        "--train_split",
        default="train",
        help="Dataset split name to use for training rows.",
    )
    parser.add_argument(
        "--val_split",
        default="test",
        help="Dataset split name to use for validation rows.",
    )
    parser.add_argument(
        "--train_data_size",
        type=int,
        default=None,
        help="Number of placeholder train rows to create in `env_pool` mode. Defaults to the train split size.",
    )
    parser.add_argument(
        "--val_data_size",
        type=int,
        default=None,
        help="Number of placeholder val rows to create in `env_pool` mode. Defaults to the val split size.",
    )
    parser.add_argument(
        "--prompt",
        default="",
        help="Static prompt placeholder stored in the parquet. ScienceWorld observations come from the environment.",
    )
    parser.add_argument(
        "--simplification_str",
        default="",
        help="Simplification string injected into each row's env_kwargs in `env_kwargs` mode.",
    )
    args = parser.parse_args()

    dataset_path = os.path.abspath(os.path.expanduser(args.dataset))
    local_dir = os.path.abspath(os.path.expanduser(args.local_dir))
    os.makedirs(local_dir, exist_ok=True)

    with open(dataset_path, encoding="utf-8") as f:
        dataset = json.load(f)

    train_records = dataset.get(args.train_split, [])
    val_records = dataset.get(args.val_split, [])
    if not train_records:
        raise ValueError(f"No records found in split `{args.train_split}` from {dataset_path}")
    if not val_records:
        raise ValueError(f"No records found in split `{args.val_split}` from {dataset_path}")

    if args.sampling_mode == "env_pool":
        train_rows = _build_placeholder_rows(
            size=args.train_data_size or len(train_records),
            split=args.train_split,
            prompt=args.prompt,
        )
        val_rows = _build_placeholder_rows(
            size=args.val_data_size or len(val_records),
            split=args.val_split,
            prompt=args.prompt,
        )
    else:
        train_rows = _build_fixed_rows(
            train_records,
            split=args.train_split,
            prompt=args.prompt,
            simplification_str=args.simplification_str,
        )
        val_rows = _build_fixed_rows(
            val_records,
            split=args.val_split,
            prompt=args.prompt,
            simplification_str=args.simplification_str,
        )

    train_path = os.path.join(local_dir, "train.parquet")
    val_path = os.path.join(local_dir, "test.parquet")

    _write_parquet(train_rows, train_path)
    _write_parquet(val_rows, val_path)

    print(
        f"Wrote {len(train_rows)} ScienceWorld train rows to {train_path} "
        f"(sampling_mode={args.sampling_mode}, source_pool={len(train_records)})"
    )
    print(
        f"Wrote {len(val_rows)} ScienceWorld val rows to {val_path} "
        f"(sampling_mode={args.sampling_mode}, source_pool={len(val_records)})"
    )

    if args.hdfs_dir:
        makedirs(args.hdfs_dir)
        copy(src=local_dir, dst=args.hdfs_dir)
        print(f"Copied processed ScienceWorld parquet files to {args.hdfs_dir}")


if __name__ == "__main__":
    main()
