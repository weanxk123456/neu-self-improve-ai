# INFO7375 Final Project — Part 2: Flow-GRPO Transfer to ProverQA

## Results at a glance

All four methods were evaluated on the same 1,500 ProverQA examples. Task-specific Flow-GRPO achieved **60.87%**, compared with **59.67%** for the Part 1 checkpoint, **60.20%** for untuned AgentFlow, and **55.87%** for direct inference. Task-specific training produced a small overall improvement, concentrated in Easy problems. The strongest observed gain came from introducing the AgentFlow workflow.

## 1. Task and dataset

Part 2 evaluates whether a planner trained on generic reasoning/search data transfers to a new task, and whether training on the new task provides additional benefit.

The selected dataset is **ProverQA**, introduced in *Large Language Models Meet Symbolic Provers for Logical Reasoning Evaluation*, first published on February 10, 2025 and accepted at ICLR 2025. ProverQA is not among the evaluation datasets listed in the AgentFlow paper.

Each problem supplies premises and a statement. The model selects the answer defined by the options:

| Label | Meaning |
|---|---|
| A | True: the statement follows from the premises |
| B | False: its negation follows from the premises |
| C | Uncertain: neither follows from the premises |

The preparation protocol uses the official 5,000 training examples, reserving 200 as validation data and using the remaining 4,800 for training. The official development benchmark is used as the final evaluation set: 500 Easy, 500 Medium, and 500 Hard examples. The training source includes both binary and three-option questions; the original options are preserved.

The data revision is pinned to `ae8a806c412c90088525d7bfba246e4572181848`. Source hashes, split sizes and preparation details are recorded in `data/proverqa/manifest.json`. Training and evaluation schemas are converted separately. Reference answers are used for rewards/scoring; reference reasoning and symbolic solutions are excluded from the model's problem input.

Sources:

- [ProverQA paper](https://arxiv.org/abs/2502.06563)
- [Official dataset](https://huggingface.co/datasets/opendatalab/ProverQA)
- [Official ProverGen repository](https://github.com/opendatalab/ProverGen)
- [AgentFlow paper](https://arxiv.org/abs/2510.05592)

## 2. Four experimental conditions

| Result label | System | Planner weights |
|---|---|---|
| `direct` | Qwen2.5-7B-Instruct directly answers the problem | Original base model |
| `agentflow` | AgentFlow with reasoning, verification and final generation | Original base model |
| `part1` | Same AgentFlow workflow | LoRA checkpoint from Part 1 retraining |
| `part2` | Same AgentFlow workflow | New LoRA trained on ProverQA |

The original Part 1 adapter was lost during storage cleanup. The `part1` row uses the subsequently retrained Part 1 adapter, not the deleted adapter. The original Part 1 Bamboogle score must not be attributed to this replacement checkpoint without reevaluation.

The Part 2 training configuration initializes a fresh Planner LoRA from the base Qwen model. It does not continue training the Part 1 adapter. Only the planner's LoRA parameters are updated; Executor, Verifier and Generator use the frozen base model.

For ProverQA, all three AgentFlow conditions share the same task prompts and offline `reason`/`finish` action set. External search is disabled because the premises define the problem world. A legacy search action from the Part 1 planner receives a tool error. This experiment therefore measures transfer under a common task-adapted workflow, rather than unchanged deployment of the original search system.

## 3. Configuration and scoring

| Setting | Value / record |
|---|---|
| Base model | `Qwen/Qwen2.5-7B-Instruct` |
| Maximum AgentFlow turns | 3 |
| Total context budget | 4,096 tokens |
| Maximum generated tokens per call | 256 |
| Seed | 42 |
| Evaluation generation | Greedy decoding in the supplied implementation |
| Requested Part 2 training budget | 100 steps |
| Default rollout group size | 4 trajectories per training question |
| Default planner rollout temperature | 0.5 |
| Default LoRA | Rank 16, alpha 32; q/k/v/o projections |
| Default optimizer settings | AdamW, learning rate 1e-5, KL coefficient 0.001, clipping 0.2 |
| Effective optimizer updates | Recorded in `train_part2/status.json` and `train.jsonl` |

The inference settings above match the supplied run command. Training defaults describe the provided implementation; the saved training `config.json` is authoritative if any values were changed. Hardware and effective optimizer updates are not inferred from the evaluation summary.

One training step samples a group of complete trajectories for one training question. Final-answer rewards are normalized within the group and applied to that trajectory's planner turns. Only generated planner tokens contribute to the policy loss. Groups with identical rewards are skipped, so 100 requested steps need not equal 100 optimizer updates or an epoch over the training set.

Accuracy is the fraction of correctly parsed final labels. Conflicting or unparseable labels count as incorrect. All four runs had zero invalid final outputs. This is label Accuracy, not the normalized EM metric used in the earlier Bamboogle experiment.

The runs report `complete: true`, `subset: false`, and `n: 1500`. Their evaluation fingerprints match:

```text
data_sha256:
0855bd8fff5aea7bdf42345279dbcdfb2fbe2dda66c294745c5937d252783e4c

evaluation_id_sha256:
318bf8bce96468a61e11cdd7665e081ebdbfda135503a89b837b0629fb674ba0
```

## 4. Results

All accuracy values are percentages. Each difficulty contains 500 examples.

| Method | Correct / 1,500 | Overall | Easy | Medium | Hard | Invalid |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct direct | 838 | 55.87 | 69.60 | 55.80 | 42.20 | 0 |
| AgentFlow, untuned | 903 | 60.20 | 82.00 | 56.80 | 41.80 | 0 |
| AgentFlow + Part 1 LoRA | 895 | 59.67 | 81.20 | 56.20 | 41.60 | 0 |
| AgentFlow + Part 2 LoRA | **913** | **60.87** | **84.20** | 56.60 | 41.80 | 0 |

| Comparison | Net additional correct answers | Accuracy difference, percentage points |
|---|---:|---:|
| Untuned AgentFlow − direct | +65 | +4.33 |
| Part 1 − untuned AgentFlow | −8 | −0.53 |
| Part 2 − Part 1 | +18 | +1.20 |
| Part 2 − untuned AgentFlow | +10 | +0.67 |
| Part 2 − direct | +75 | +5.00 |

Differences are calculated from unrounded counts. “Net additional” does not mean only that many predictions changed: gains and regressions may cancel.

## 5. Interpretation

### The workflow provides the largest observed overall gain

Untuned AgentFlow outperforms direct inference by 4.33 percentage points. Most of the difference occurs on Easy problems: 82.00% versus 69.60%, a net gain of 62 answers. Medium contributes five additional correct answers, while Hard loses two. The overall benefit is therefore strongly difficulty-dependent.

This comparison changes both the workflow and inference compute. It does not isolate the contribution of planning from extra model calls, verification, or generation prompts.

### Task-specific tuning gives a modest additional benefit

Part 2 improves over the Part 1 checkpoint by 1.20 percentage points, or 18 net answers. By difficulty, this consists of:

| Difficulty | Part 1 correct | Part 2 correct | Net difference |
|---|---:|---:|---:|
| Easy | 406 | 421 | +15 |
| Medium | 281 | 283 | +2 |
| Hard | 208 | 209 | +1 |

Fifteen of the eighteen net additional answers come from Easy problems. Relative to untuned AgentFlow, Part 2 gains eleven Easy answers, loses one Medium answer, and leaves the Hard count unchanged. The experiment shows a small overall adaptation benefit, with little observed improvement on harder reasoning.

Possible explanations include the limited training budget, skipped equal-reward groups, and the fact that only the planner is trained. These are hypotheses to investigate through training logs and paired trajectories, not conclusions established by the aggregate scores.

### Transfer is usable, but the learned transfer benefit is not established

The Part 1 checkpoint reaches 59.67%, close to the task-specific checkpoint's 60.87%. It can operate within the new task workflow without ProverQA training. However, it is also slightly below untuned AgentFlow at 60.20%.

The appropriate conclusion is that the two trained checkpoints have similar aggregate performance in this setting, while the incremental benefit of transferred Flow-GRPO training over the untuned workflow is not demonstrated. The small Part 1–Part 2 gap alone does not prove strong generalization of the learned planner.

### Hard reasoning remains the main bottleneck

Hard accuracy stays between 41.60% and 42.20% for all four methods. Direct inference is numerically highest on Hard, while Part 2 is highest overall. Zero invalid outputs indicates that final-label formatting does not explain this plateau. Per-example inspection is needed to identify errors involving deductions, negation, disjunction or premature termination.

These are single-run comparisons. Statistical significance and equivalence have not been tested. Since the same examples were evaluated, a paired test or paired bootstrap on the prediction files would be appropriate; aggregate counts alone do not reveal the number of discordant pairs.

## 6. Reproduction

Run from the directory containing `run_part2.sh`, using the project's Python environment. Dependencies are pinned in `requirements.txt`; Python 3.11 is recommended.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python prepare_proverqa.py

export PART1_ADAPTER="/path/to/part1_retrain/adapter_final"

bash run_part2.sh --steps 100 --out ./results_part2
```
