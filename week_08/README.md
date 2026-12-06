# Weight-space programming for games

Two experiments use different learners. In the comparison, Astra writes a fixed
game policy in one response. In the trainer, a language model samples all weights
of a small policy, plays real control episodes through that policy, and updates
its own LoRA parameters using PPO.

## Setup on HPC

Use Python 3.11 in a writable environment. Run commands from this directory.
On a GPU node, check that the installed PyTorch sees CUDA before starting the 7B run.

~~~bash
export WSP_ROOT="/scratch/$USER/wsp_week"
mkdir -p "$WSP_ROOT"
export HF_HOME="$WSP_ROOT/hf" PIP_CACHE_DIR="$WSP_ROOT/pip"
export TMPDIR="$WSP_ROOT/tmp"
mkdir -p "$TMPDIR"
python3.11 -m venv "$WSP_ROOT/venv"
source "$WSP_ROOT/venv/bin/activate"
python -m pip install wheel setuptools swig
python -m pip install --no-build-isolation -r requirements.txt
python -c 'import torch, gymnasium; print(torch.__version__, torch.cuda.is_available())'
~~~

LunarLander uses Box2D and may require a C++ compiler and SWIG during installation.
A local Hugging Face model directory can be passed to --model on offline nodes.

## 1. PPO versus one-shot Astra

The default list comes from the earlier Week 03 five-environment report.
Confirm the course's week-number reference. Original PPO checkpoints were
deleted. This repo trains replacement Stable-Baselines3 PPO baselines with one
training seed, default SB3 hyperparameters, tanh game-specific hidden widths
and a chosen budget of 200,000 steps per game (rounded up to complete rollouts).
These are new experiments. For exact historical PPO settings use the original
training pipeline and adapt its checkpoint loader. Keep train budgets fixed
before seeing Astra scores. Full PPO training and scoring can take hours.

~~~bash
R="$WSP_ROOT/comparison"
python compare.py prepare --root "$R"
python compare.py train --root "$R" --steps 200000 --seed 42
~~~

For each game, open its prompt.txt in a fresh **GPT-6 Astra** conversation
with tools disabled. Send exactly this prompt, including the game source.
Save the first complete raw assistant response in that game's astra.txt. Keep
the prompt, model label, date and original text for your walkthrough.
Do not provide baseline results or retry after scoring. If the reply fails
parsing, record an invalid attempt. Score the other games using --games.
Never report a parser failure as a measured game score.

~~~bash
python compare.py score --root "$R" --episodes 1000
python compare.py table --root "$R" --episodes 1000
~~~

The two actors share observation preprocessing, hidden widths, action-selection
distribution family, time limits and starting seeds. Compare undiscounted mean
episode returns; higher wins even with negative returns. Store per-episode
pairs in episodes.csv. A tie counts as no win. This adapts Experiment 5 to
Gymnasium with native dynamics, without the article's MinAtar sticky actions.
The sparse response format can represent every coefficient but needs more text
for dense policies. Pendulum uses a sampled Gaussian action clipped to bounds.

Only after all five wins run the same prepare/train/score commands with
--games MountainCar-v0. Generate a fresh Astra response for that game.
Then pass all six IDs to table. If Astra also wins there, no counterexample has
been found yet; register another environment with compatible spaces in games.py.
Use a separate --root and small episode count for debugging to preserve final results.

## 2. Train the weight programmer for one iteration

~~~bash
python trainer.py --tiny --steps 1 --out "$WSP_ROOT/test_tiny"
python trainer.py --model Qwen/Qwen2.5-7B-Instruct --steps 1 --batch 2 --out "$WSP_ROOT/test_7b"
~~~

The offline tiny Qwen checks the same trainer. Use the 7B run as the assignment
evidence. A BF16-capable GPU with ample memory is recommended (e.g. 80 GB);
this program loads full base weights, without quantization. The base remains frozen.
If interrupted, start a fresh output directory. No optimizer resume is implemented.

The outer task is a small family of one-dimensional games. The text prompt describes
the dynamics, objective, actions, observation and complete [2,2,2] network.
The transformer chooses 12 coefficient codes in sequence: two full matrices and
two bias vectors. Each digit maps to a signed scalar. The nine-way constrained
distribution is used identically for generation and PPO scoring. This deliberately
limits coefficient precision and network size so that every sample is executable.
During play, only the constructed network sees the current state.

tasks.json defines four training tasks and three held-out tasks. Two eval tasks
use new parameter combinations; braking also holds out the objective. Training
initial states use seeds below one million. The eval slice uses sixteen disjoint
seeds beginning at one million. Episode reward is the average utility across 24
steps. The transformer receives the average over four initial states as a single
terminal reward. The batch evaluates multiple sampled networks on the same task
and initial states. One iteration tests the update pipeline; it cannot establish
generalization or training efficacy.

Success evidence: train.jsonl contains actual sampled coefficients, returns,
finite losses and a positive lora_max_delta. summary.json contains post-update
held-out returns. adapter/ and critic.pt hold learned parameters. The tiny base is
random; its seed and config in trainer.py are needed to reconstruct it.

## Five-minute walkthrough

1. Show the table from compare.py (about 90 seconds). Report training budget,
   evaluation episode count, paired seeds and whether a sixth game was needed.
2. Draw the loop (60 seconds): task description → LoRA transformer → 12 weight
   tokens → fixed network plays game → terminal return → PPO update.
3. Walk through trainer.py (about 2 minutes). Show a real log line from the 7B run.

~~~text
choose a training game and four starting seeds
sample B networks, storing token log probabilities and values
construct each network and average its episode rewards
advantage[t] = terminal return - old value[t]
for two PPO epochs:
    recompute token probabilities and value estimates
    minimize clipped actor loss + 0.5 * value MSE
    backpropagate, clip gradients, update LoRA and critic
verify adapter changed, save weights, evaluate on held-out games
~~~

Use the remaining time for the trainer's limitations or questions. The optional
WeightCode extra-credit experiment is outside this implementation.

Reference: https://rikiyat.github.io/blog/weight-space-programming/
