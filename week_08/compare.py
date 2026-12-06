"""Prepare one-shot prompts, replace missing PPO checkpoints, and score policies."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from torch import nn
from games import GAMES, make, prompt, astra_actor, episode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prepare", "train", "score", "table"])
    p.add_argument("--root", type=Path, default=Path("runs/comparison"))
    p.add_argument("--games", nargs="+", choices=list(GAMES), default=list(GAMES)[:5])
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42, help="PPO training seed")
    args = p.parse_args()
    if min(args.steps, args.episodes) < 1:
        p.error("steps and episodes must be positive")
    rows = []
    for game in args.games:
        path = args.root / game
        path.mkdir(parents=True, exist_ok=True)
        env = make(game)
        try:
            if args.command == "prepare":
                (path / "prompt.txt").write_text(prompt(env, game))
                print("Save Astra's single original response to", path / "astra.txt")
            elif args.command == "train":
                checkpoint = path / "ppo.zip"
                if checkpoint.exists():
                    print("Keeping existing checkpoint:", checkpoint)
                    continue
                model = PPO("MlpPolicy", env, device="cpu", seed=args.seed, verbose=1,
                            policy_kwargs=dict(activation_fn=nn.Tanh, net_arch=GAMES[game][0]))
                model.learn(args.steps)
                model.save(checkpoint)
                (path / "training.json").write_text(json.dumps(dict(
                    requested_steps=args.steps, actual_steps=model.num_timesteps, seed=args.seed)))
            elif args.command == "score":
                response = (path / "astra.txt").read_text()
                predict = astra_actor(env, game, response)
                model = PPO.load(path / "ppo.zip", device="cpu")
                with (path / "episodes.csv").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["seed", "ppo", "astra"])
                    for seed in range(100_000, 100_000 + args.episodes):
                        ppo = episode(env, lambda obs: model.predict(obs, deterministic=False)[0], seed)
                        writer.writerow([seed, ppo, episode(env, predict, seed)])
                print(game, "completed", args.episodes, "episodes per method", flush=True)
                (path / "response.sha256").write_text(hashlib.sha256(response.encode()).hexdigest())
            else:
                with (path / "episodes.csv").open() as f:
                    scores = list(csv.DictReader(f))
                if len(scores) != args.episodes:
                    raise ValueError(f"{game}: expected {args.episodes} completed pairs")
                a = np.array([[float(row["ppo"]), float(row["astra"])] for row in scores])
                ppo, astra = a.mean(axis=0)
                rows.append((game, len(a), ppo, astra, astra - ppo))
        finally:
            env.close()
    if rows:
        print("|Game|N|PPO|Astra|Astra − PPO|")
        print("|---|---:|---:|---:|---:|")
        for game, n, ppo, astra, diff in rows:
            print(f"|{game}|{n}|{ppo:.2f}|{astra:.2f}|{diff:+.2f}|")
        if set(args.games) == set(list(GAMES)[:5]):
            print("Sixth environment required." if all(r[-1] > 0 for r in rows)
                  else "Sixth environment not required.")
if __name__ == "__main__":
    main()
