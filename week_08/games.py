"""Create matched actor architectures and score both actors with identical rules."""
import json
import inspect
import gymnasium as gym
import numpy as np
import torch
from torch import nn

# The sixth environment is only requested after five wins.
GAMES = {
    "CartPole-v1": ([64, 64], 500),
    "Acrobot-v1": ([64, 64], 500),
    "LunarLander-v3": ([128, 128], 1000),
    "Pendulum-v1": ([64, 64], 200),
    "CliffWalking-v1": ([32], 200),
    "MountainCar-v0": ([64, 64], 200),
}


def make(game):
    return gym.make(game, max_episode_steps=GAMES[game][1])


def architecture(env, game):
    obs, act = env.observation_space, env.action_space
    inputs = obs.n if isinstance(obs, gym.spaces.Discrete) else int(np.prod(obs.shape))
    outputs = act.n if isinstance(act, gym.spaces.Discrete) else int(np.prod(act.shape))
    return [int(inputs), *GAMES[game][0], int(outputs)]


def prompt(env, game):
    dims = architecture(env, game)
    continuous = isinstance(env.action_space, gym.spaces.Box)
    action = ("Output is Gaussian mean; an additional scalar log_std (initially zero) "
              "controls Gaussian noise. Sample then clip to action bounds."
              if continuous else "Output is one logit per action. Sample from softmax.")
    return f"""Construct a fixed policy for {game} in one response. No tools, interaction,
rollouts, training data, optimization or feedback. Maximize undiscounted episode
return over at most {GAMES[game][1]} steps. Raw vector observations, or one-hot
encoding for integer states. Layer widths: {dims}. Use tanh after each hidden
layer. Final layer is linear. {action}
Return JSON assigning sparse coefficients to initially zero tensors:
{{"weights":[[layer,out_index,in_index,value],...],"biases":[[layer,out_index,value],...]}}
Use zero-based indices. Omitted values stay zero. Each entry sets one scalar.
For continuous actions add "log_std": number in [-5,2]. All entries must be finite.
Return a JSON object only. Write all weights yourself.

Game rules and implementation:
{inspect.getsource(inspect.getmodule(type(env.unwrapped)))}
"""


def parse_reply(raw):
    raw = raw.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines[-1].strip() != "```":
            raise ValueError("Incomplete code fence")
        raw = "\n".join(lines[1:-1])
    return json.loads(raw)


def astra_actor(env, game, raw):
    dims = architecture(env, game)
    layers = [nn.Linear(a, b) for a, b in zip(dims, dims[1:])]
    continuous = isinstance(env.action_space, gym.spaces.Box)
    spec = parse_reply(raw)
    allowed = {"weights", "biases"} | ({"log_std"} if continuous else set())
    if not isinstance(spec, dict) or set(spec) - allowed:
        raise ValueError("Unexpected response keys")
    with torch.no_grad():
        for layer in layers:
            layer.weight.zero_()
            layer.bias.zero_()
        for key in ("weights", "biases"):
            seen = set()
            for row in spec[key]:
                index, val = tuple(row[:-1]), row[-1]
                if len(index) != (3 if key == "weights" else 2):
                    raise ValueError(f"Invalid {key} row")
                if not all(type(i) is int and i >= 0 for i in index) or index in seen:
                    raise ValueError(f"Invalid or repeated index: {index}")
                seen.add(index)
                layer = layers[index[0]]
                tensor = layer.weight if key == "weights" else layer.bias
                if type(val) not in (int, float) or not np.isfinite(float(val)):
                    raise ValueError("Invalid coefficient")
                tensor[index[1:]] = val
    log_std = float(spec.get("log_std", 0))
    if not -5 <= log_std <= 2:
        raise ValueError("Invalid log_std")

    def predict(obs):
        if isinstance(env.observation_space, gym.spaces.Discrete):
            obs = np.eye(dims[0], dtype=np.float32)[int(obs)]
        x = torch.as_tensor(obs, dtype=torch.float32).flatten()
        for layer in layers[:-1]:
            x = torch.tanh(layer(x))
        y = layers[-1](x)
        if continuous:
            return np.clip((y + np.exp(log_std) * torch.randn_like(y)).numpy(),
                           env.action_space.low, env.action_space.high)
        return torch.distributions.Categorical(logits=y).sample().item()
    return predict


@torch.inference_mode()
def episode(env, predict, seed):
    torch.manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    total = 0.0
    while True:
        action = predict(obs)
        if isinstance(env.action_space, gym.spaces.Discrete):
            action = int(np.asarray(action).item())
        obs, reward, done, truncated, _ = env.step(action)
        total += float(reward)
        if done or truncated:
            return total
