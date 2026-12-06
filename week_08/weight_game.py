"""Small control games whose policies can be specified completely in 12 tokens."""
import numpy as np

LEVELS = np.array([-4., -2., -1., -.5, 0., .5, 1., 2., 4.])
GOALS = {"balance": "minimize abs(position)", "right": "maximize position",
         "left": "minimize position", "brake": "minimize abs(velocity)"}


def description(t):
    return (f"Write all coefficients of a game policy. Goal: {GOALS[t['goal']]}. "
            f"State [position, velocity]. Action a=0 or 1. Each step velocity becomes "
            f"{t['drag']}*velocity + {t['push']}*{t['axis']}*(2*a-1); clip velocity "
            "then position+velocity to [-1,1]. Horizon 24. Network: two inputs, two "
            "tanh hidden units, two linear logits, greedy action (ties choose 0). "
            "Write 12 digits in row-major order: W1[2,2], b1[2], W2[2,2], b2[2]. "
            "Digit 0..8 maps respectively to -4,-2,-1,-0.5,0,0.5,1,2,4. Digits:")


def reward(task, digits, seeds):
    if len(digits) != 12 or any(not 0 <= d < 9 for d in digits):
        raise ValueError("Expected 12 coefficient codes")
    w = LEVELS[digits]
    scores = []
    for seed in seeds:
        x, v = np.random.default_rng(seed).uniform(-.7, .7, 2)
        total = 0.
        for _ in range(24):
            hidden = np.tanh(w[:4].reshape(2, 2) @ [x, v] + w[4:6])
            action = int(np.argmax(w[6:10].reshape(2, 2) @ hidden + w[10:]))
            v = np.clip(task["drag"] * v + task["push"] * task["axis"] * (2*action-1), -1, 1)
            x = np.clip(x + v, -1, 1)
            utility = {"balance": -abs(x), "right": x, "left": -x, "brake": -abs(v)}
            total += utility[task["goal"]]
        scores.append(total / 24)
    return float(np.mean(scores))
