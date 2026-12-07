"""SCAN (Lake & Baroni, 2018) generated from its published grammar, add-primitive 'jump' split.

The grammar yields exactly 20,910 commands. The official add-primitive split trains on the
13,203 commands without 'jump' plus 'jump' alone (repeated 1,467 times, 14,670 lines) and
tests on the 7,706 other commands that contain 'jump'. As in the WeightCode paper, 3,000 of
the old commands are held out of training for old-behavior checks, selection and test.
"""
import random
from functools import lru_cache

PRIMS = {"walk": "I_WALK", "look": "I_LOOK", "run": "I_RUN", "jump": "I_JUMP"}
TURNS = {"left": "I_TURN_LEFT", "right": "I_TURN_RIGHT"}
SRC_VOCAB = ["<pad>", "walk", "look", "run", "jump", "turn", "left", "right",
             "opposite", "around", "twice", "thrice", "and", "after"]
TGT_VOCAB = ["<pad>", "<bos>", "<eos>", "I_WALK", "I_LOOK", "I_RUN", "I_JUMP",
             "I_TURN_LEFT", "I_TURN_RIGHT"]
JUMP_COPIES = 14_670 - 13_203  # official number of 'jump' lines in the training file


def _verb(w):
    if len(w) == 1:
        return [PRIMS[w[0]]]
    if len(w) == 2:
        t = TURNS[w[1]]
        return [t] if w[0] == "turn" else [t, PRIMS[w[0]]]
    x, mode, d = w
    t = TURNS[d]
    act = [] if x == "turn" else [PRIMS[x]]
    if mode == "opposite":
        return [t, t] + act
    if mode == "around":
        return ([t] + act) * 4
    raise ValueError(" ".join(w))


@lru_cache(maxsize=None)
def interpret(cmd):
    """The interpretation grammar: the rule given to the weight program."""
    w = cmd.split()
    if "and" in w:
        i = w.index("and")
        return interpret(" ".join(w[:i])) + interpret(" ".join(w[i + 1:]))
    if "after" in w:
        i = w.index("after")
        return interpret(" ".join(w[i + 1:])) + interpret(" ".join(w[:i]))
    if w[-1] == "twice":
        return _verb(w[:-1]) * 2
    if w[-1] == "thrice":
        return _verb(w[:-1]) * 3
    return _verb(w)


def all_commands():
    u = list(PRIMS)
    d = [f"{x} {y}" for x in u for y in TURNS] + [f"turn {y}" for y in TURNS]
    v = u + d + [f"{x} {m} {y}" for x in u + ["turn"] for m in ("opposite", "around") for y in TURNS]
    s = v + [f"{x} twice" for x in v] + [f"{x} thrice" for x in v]
    return s + [f"{a} {c} {b}" for a in s for c in ("and", "after") for b in s]


def splits(seed=0):
    """Fixed splits, identical for every network seed."""
    cmds = all_commands()
    old = [c for c in cmds if "jump" not in c.split()]
    new = [c for c in cmds if "jump" in c.split() and c != "jump"]
    rng = random.Random(seed)
    rng.shuffle(old)
    rng.shuffle(new)
    old_check, old_sel, old_test, train_old = old[:1000], old[1000:2000], old[2000:3000], old[3000:]
    k = len(new) // 3
    return dict(
        train=train_old + ["jump"] * JUMP_COPIES,
        given_old=train_old[:64],            # the 64 old commands in the task knowledge I
        old_check=old_check, old_sel=old_sel, old_test=old_test,
        new_check=new[:k], new_sel=new[k:2 * k], new_test=new[2 * k:],
    )


if __name__ == "__main__":
    c = all_commands()
    sp = splits()
    print("total", len(c), "unique", len(set(c)))
    print({k: len(v) for k, v in sp.items()})
    print("longest output", max(len(interpret(x)) for x in c))
