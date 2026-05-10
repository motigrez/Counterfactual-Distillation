# Counterfactual Distillation

This repository contains an anonymized implementation of **Counterfactual
Distillation**, built on top of the `verl-agent` training stack. The codebase
keeps the original verl-agent environment and trainer infrastructure, and adds
dataset-specific pipelines for collecting rollback trees, extracting
counterfactual SFT data, evaluating pass@k, and running GRPO training.

## Method

Counterfactual Distillation turns interaction-time reflection into supervised
policy updates.

1. **Tree-structured exploration.** During rollout, the agent periodically
   reviews its trajectory, or reviews immediately after failure. The reflection
   selects a previous step `tau` and writes a short experience summary that
   diagnoses the mistake and suggests a fix.

2. **Rollback and branching.** The environment is reset and replayed to the
   state before `tau`. The model then chooses a revised action under the
   experience-augmented prompt, and the branch continues as a new rollout.

3. **Experience-to-policy distillation.** For each successful branch, the
   experience text is removed from the prompt. The revised action is used as the
   target for the original history, so the policy learns to act as if the
   experience had already been internalized.

4. **Behavior rehearsal.** Successful trajectory steps are mixed into the SFT
   data to preserve the base policy's task competence while adding
   counterfactual corrections.

The implementation follows the paper settings: rollback-tree depth defaults to
`3`; WebShop and Sokoban reflect every `5` steps; ALFWorld and ScienceWorld
reflect every `10` steps.

## Repository Layout

```text
agent_system/               verl-agent environment managers and env wrappers
Counterfactual-Distillation/
  sokoban/                  Sokoban rollback collection and pass@k evaluation
  webshop/                  WebShop rollback collection and pass@k evaluation
  alfworld/                 ALFWorld rollback collection and pass@k evaluation
  scienceworld/             ScienceWorld rollback collection and pass@k evaluation
scripts/
  collect_counterfactual_data.sh
  evaluate_passk.sh
  serve_model.sh
  merge_model.sh
training_scripts/           Basic GRPO runs for each supported environment
verl/                       verl trainer and worker code
```

## Setup

Install the base dependencies in your preferred Python environment:

```bash
pip install -r requirements.txt
pip install -e .
```

Optional environment-specific dependencies are required for ALFWorld,
ScienceWorld, WebShop, and vLLM serving. Follow the upstream installation
instructions for those environments when running the corresponding scripts.

## Serving a Model

Start an OpenAI-compatible local server:

```bash
MODEL_PATH=Qwen/Qwen2.5-7B-Instruct TP=4 scripts/serve_model.sh
```

All collection and evaluation scripts use `BASE_URL` and `API_KEY`:

```bash
export BASE_URL=http://localhost:8000/v1
export API_KEY=EMPTY
```

## Collect Counterfactual Data

Use the unified shell wrapper:

```bash
TASK=sokoban MODEL=Qwen/Qwen2.5-7B-Instruct scripts/collect_counterfactual_data.sh
TASK=webshop MODEL=Qwen/Qwen2.5-7B-Instruct scripts/collect_counterfactual_data.sh
TASK=alfworld MODEL=Qwen/Qwen2.5-7B-Instruct scripts/collect_counterfactual_data.sh
SCIENCEWORLD_DATASET=/path/to/dataset.json TASK=scienceworld MODEL=Qwen/Qwen2.5-7B-Instruct scripts/collect_counterfactual_data.sh
```

Or call a dataset script directly:

```bash
python Counterfactual-Distillation/sokoban/collect_sokoban_rollback_and_data.py pipeline \
  --seeds Counterfactual-Distillation/sokoban/sokoban_seeds.json \
  --model Qwen/Qwen2.5-7B-Instruct \
  --base-url http://localhost:8000/v1 \
  --output-dir outputs/sokoban/rollback \
  --output outputs/sokoban/rollback/sft_data.parquet
```

Each pipeline writes raw rollback trees under `outputs/<task>/rollback/samples`
and SFT rows to parquet/json.

## Evaluate pass@k

```bash
TASK=sokoban MODEL=Qwen/Qwen2.5-7B-Instruct MODE=avg K=4 scripts/evaluate_passk.sh
TASK=webshop MODEL=Qwen/Qwen2.5-7B-Instruct MODE=retry K=8 scripts/evaluate_passk.sh
```

For ScienceWorld:

```bash
SCIENCEWORLD_DATASET=/path/to/dataset.json \
TASK=scienceworld MODEL=Qwen/Qwen2.5-7B-Instruct MODE=avg K=4 \
scripts/evaluate_passk.sh
```

## Train with verl-agent

Basic GRPO entrypoints are in `training_scripts/`:

```bash
bash training_scripts/run_sokoban_text_qwen.sh
bash training_scripts/run_webshop_qwen.sh
bash training_scripts/run_alfworld_text_qwen.sh
SCIENCEWORLD_DATASET=/path/to/dataset.json bash training_scripts/run_scienceworld_text_qwen.sh
```

Override paths and batch sizes through environment variables such as
`MODEL_PATH`, `DATA_DIR`, `TRAIN_DATA_SIZE`, `VAL_DATA_SIZE`, `GROUP_SIZE`,
`NUM_GPUS`, and `NNODES`.

## Notes

- No API tokens or machine-specific absolute paths are required by default.
- Generated outputs should be written under `outputs/` or another local path
  outside version control.
- The environment wrappers and trainers are inherited from verl-agent; the
  Counterfactual Distillation additions live primarily under `Counterfactual-Distillation/`, `scripts/`,
  and `training_scripts/`.

