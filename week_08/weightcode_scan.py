"""WeightCode, SCAN add-primitive: install 'jump' into a trained Transformer with a weight program.

Replicates the CPU experiment of Li, Cui et al. (2026), Sec. 4.1 / Tab. 2 / Tab. 9:
  "moves the embedding of jump to the centroid of those of walk, look and run and adds an
   output row and bias for its action that win where the actions of those three tie" (257 weights).

Commands
  train    train a seq2seq Transformer on the add-primitive training split (CPU is fine)
  run      base eval -> weight program under 8 checks + retention rule -> fine-tuning baseline
           under the same checks and rule -> one read of the held-out test split
  reuse    rerun the kept program on an independently trained network vs. copying its edit
"""
import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from scan_data import SRC_VOCAB, TGT_VOCAB, interpret, splits

PAD, BOS, EOS = 0, 1, 2
S2I = {w: i for i, w in enumerate(SRC_VOCAB)}
T2I = {w: i for i, w in enumerate(TGT_VOCAB)}
WORDS3 = ("walk", "look", "run")
ACTS3 = ("I_WALK", "I_LOOK", "I_RUN")
ACT_IDS = [T2I[a] for a in ACTS3]
J_SRC, J_TGT = S2I["jump"], T2I["I_JUMP"]
DEV = torch.device("cpu")
RETENTION = -5          # S_old >= -5 of 1,000 old check commands (paper, SCAN)
MAX_CHECKS = 8


# ----------------------------------------------------------------------------- data
def enc_src(cmds):
    x = torch.zeros(len(cmds), max(len(c.split()) for c in cmds), dtype=torch.long)
    for i, c in enumerate(cmds):
        ids = [S2I[w] for w in c.split()]
        x[i, :len(ids)] = torch.tensor(ids)
    return x


def enc_tgt(seqs):
    y = torch.zeros(len(seqs), max(len(s) for s in seqs) + 2, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids = [BOS] + [T2I[a] for a in s] + [EOS]
        y[i, :len(ids)] = torch.tensor(ids)
    return y


# ----------------------------------------------------------------------------- model
class Seq2Seq(nn.Module):
    """Encoder-decoder Transformer, width 128. Decoder input embedding and output layer are
    tied, so an action's output row is tgt_emb.weight[a] plus out_bias[a]."""

    def __init__(self, d=128, heads=4, layers=2, ff=512, drop=0.1):
        super().__init__()
        self.src_emb = nn.Embedding(len(SRC_VOCAB), d)
        self.tgt_emb = nn.Embedding(len(TGT_VOCAB), d)
        self.src_pos = nn.Embedding(16, d)
        self.tgt_pos = nn.Embedding(64, d)
        self.tf = nn.Transformer(d_model=d, nhead=heads, num_encoder_layers=layers,
                                 num_decoder_layers=layers, dim_feedforward=ff, dropout=drop,
                                 batch_first=True, norm_first=True)
        self.out_bias = nn.Parameter(torch.zeros(len(TGT_VOCAB)))

    def encode(self, src):
        pad = src.eq(PAD)
        pos = torch.arange(src.shape[1], device=src.device)
        mem = self.tf.encoder(self.src_emb(src) + self.src_pos(pos), src_key_padding_mask=pad)
        return mem, pad

    def decode(self, mem, src_pad, tgt_in):
        t = tgt_in.shape[1]
        pos = torch.arange(t, device=tgt_in.device)
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=tgt_in.device), 1)
        h = self.tf.decoder(self.tgt_emb(tgt_in) + self.tgt_pos(pos), mem, tgt_mask=causal,
                            tgt_key_padding_mask=tgt_in.eq(PAD), memory_key_padding_mask=src_pad)
        return h @ self.tgt_emb.weight.T + self.out_bias

    def forward(self, src, tgt_in):
        return self.decode(*self.encode(src), tgt_in)


def load(path):
    ck = torch.load(path, map_location=DEV)
    m = Seq2Seq(**ck["config"]).to(DEV)
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


def clone_state(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


@torch.no_grad()
def greedy(model, cmds, bs=512, max_len=50):
    model.eval()
    out = []
    for i in range(0, len(cmds), bs):
        src = enc_src(cmds[i:i + bs]).to(DEV)
        mem, pad = model.encode(src)
        ys = torch.full((len(src), 1), BOS, dtype=torch.long, device=DEV)
        done = torch.zeros(len(src), dtype=torch.bool, device=DEV)
        for _ in range(max_len):
            nxt = model.decode(mem, pad, ys)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt.eq(EOS)
            if done.all():
                break
        for row in ys[:, 1:].tolist():
            seq = []
            for t in row:
                if t in (EOS, PAD):
                    break
                seq.append(TGT_VOCAB[t])
            out.append(seq)
    return out


def correct(model, cmds):
    return [p == interpret(c) for p, c in zip(greedy(model, cmds), cmds)]


def pct(xs):
    return 100.0 * sum(xs) / len(xs)


# ----------------------------------------------------------------------------- train
def train_cmd(a):
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    sp = splits()
    data = list(sp["train"])
    cfg = dict(d=128, heads=4, layers=a.layers, ff=512, drop=0.1)
    model = Seq2Seq(**cfg).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    steps = a.epochs * math.ceil(len(data) / a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * max(0.02, 1 - s / steps))
    print(f"train lines {len(data)}, params {sum(p.numel() for p in model.parameters()):,}")
    resume = Path(str(a.out) + ".resume.pt")
    hparams = dict(seed=a.seed, epochs=a.epochs, batch=a.batch, lr=a.lr, cfg=cfg)
    start = 1
    if resume.exists():
        if not a.resume:
            raise SystemExit(f"{resume} exists: add --resume to continue it, or delete it to start over.")
        r = torch.load(resume, map_location=DEV, weights_only=False)  # our own file
        if r["hparams"] != hparams:
            raise SystemExit(f"--resume needs the same settings as the interrupted run: {r['hparams']}")
        model.load_state_dict(r["model"])
        opt.load_state_dict(r["opt"])
        sched.load_state_dict(r["sched"])
        data = r["data"]
        random.setstate(r["py_rng"])
        torch.set_rng_state(r["torch_rng"])
        start = r["epoch"] + 1
        print(f"resumed from {resume} after epoch {r['epoch']}")
    elif a.resume:
        print("no resume file found; starting from scratch")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for ep in range(start, a.epochs + 1):
        t0, tot, n = time.time(), 0.0, 0
        model.train()
        random.shuffle(data)
        for i in range(0, len(data), a.batch):
            b = data[i:i + a.batch]
            src, tgt = enc_src(b).to(DEV), enc_tgt([interpret(c) for c in b]).to(DEV)
            logits = model(src, tgt[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1),
                                   ignore_index=PAD)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item() * len(b), n + len(b)
        msg = f"epoch {ep:3d}  loss {tot / n:.4f}  {time.time() - t0:.0f}s"
        if ep % 5 == 0 or ep == a.epochs:
            msg += f"  old_check EM {pct(correct(model, sp['old_check'])):.2f}%"
        print(msg, flush=True)
        tmp = resume.with_suffix(".tmp")  # write then rename, so a kill mid-save keeps the old file
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        data=data, py_rng=random.getstate(), torch_rng=torch.get_rng_state(),
                        epoch=ep, hparams=hparams), tmp)
        os.replace(tmp, resume)
    old = pct(correct(model, sp["old_check"]))
    new = pct(correct(model, sp["new_check"]))
    print(f"final: old_check {old:.2f}%  new_check (jump compositions) {new:.2f}%")
    if old < 95:
        print("WARNING: old commands below 95%; train longer before running the program.")
    torch.save(dict(state=model.state_dict(), config=cfg, seed=a.seed, epochs=a.epochs,
                    old_check=old, new_check=new), a.out)
    resume.unlink()
    print("saved", a.out)


# ----------------------------------------------------------------------------- weight program
def apply_edit(base, delta):
    """Write the new primitive into existing computation (257 entries)."""
    w = {k: v.clone() for k, v in base.items()}
    e = w["src_emb.weight"]
    e[J_SRC] = e[[S2I[x] for x in WORDS3]].mean(0)               # 128: jump -> centroid
    t, b = w["tgt_emb.weight"], w["out_bias"]
    t[J_TGT] = t[ACT_IDS].mean(0)                                 # 128: JUMP output row
    b[J_TGT] = b[ACT_IDS].mean() + delta                          # 1:   wins where the 3 tie
    return w


@torch.no_grad()
def tie_gaps(model, cmds):
    """Label-free: at positions where the network itself emits a primitive action, how far the
    best of WALK/LOOK/RUN is above their mean (= the JUMP logit before the bias offset)."""
    preds = greedy(model, cmds)
    src, y = enc_src(cmds).to(DEV), enc_tgt(preds).to(DEV)
    logits = model(src, y[:, :-1])
    emitted = y[:, 1:]
    mask = torch.zeros_like(emitted, dtype=torch.bool)
    for a in ACT_IDS + [J_TGT]:
        mask |= emitted.eq(a)
    l3 = logits[..., ACT_IDS]
    gaps = (l3.max(-1).values - l3.mean(-1))[mask]
    if gaps.numel() == 0:
        raise RuntimeError("network emitted no primitive action on these inputs")
    return gaps


def weight_program(model, I, scale):
    """W' = p(W, I). Reads the weights, runs forward passes on rule-generated inputs, and sets
    the one bias from the network's own logit margins (closed form, no labels, no gradients)."""
    base = clone_state(model)
    work = copy.deepcopy(model)
    delta, lo, hi = 0.0, 0.0, 0.0
    for _ in range(2):  # re-measure once with the bias in place
        work.load_state_dict(apply_edit(base, delta))
        lo = torch.quantile(tie_gaps(work, I["new_inputs"]), 0.99).item()
        hi = torch.quantile(tie_gaps(work, I["old_commands"]), 0.01).item()
        delta = lo + scale * (hi - lo)
    return apply_edit(base, delta), dict(scale=scale, delta=delta, new_gap_q99=lo, old_gap_q01=hi)


def changed(a, b):
    return int(sum((a[k] != b[k]).sum().item() for k in a))


# ----------------------------------------------------------------------------- weight program, v2
NEG = -1e4  # JUMP output disabled while measuring


@torch.no_grad()
def own_margins(model, cmds):
    """Label-free: at every position the network decodes, how far its emitted token's logit is
    above mean(WALK, LOOK, RUN), i.e. above the JUMP logit before the bias offset delta.
    JUMP takes a position exactly when delta exceeds this margin."""
    preds = greedy(model, cmds)
    src, y = enc_src(cmds).to(DEV), enc_tgt(preds).to(DEV)
    logits = model(src, y[:, :-1])
    emitted = y[:, 1:]
    margin = logits.gather(-1, emitted.unsqueeze(-1)).squeeze(-1) - logits[..., ACT_IDS].mean(-1)
    valid = emitted.ne(PAD) & logits.argmax(-1).eq(emitted)
    prim = torch.zeros_like(valid)
    for i in ACT_IDS:
        prim |= emitted.eq(i)
    return margin, valid, prim


def weight_program_v2(model, I, c):
    """Same 257-entry edit; delta from margins measured with JUMP switched off. JUMP must stay
    below every token of the old commands and every non-primitive token of the new inputs."""
    base = clone_state(model)
    work = copy.deepcopy(model)
    work.load_state_dict(apply_edit(base, NEG))
    m_old, v_old, _ = own_margins(work, I["old_commands"])
    per_cmd = torch.where(v_old, m_old, torch.full_like(m_old, float("inf"))).min(1).values
    m_new, v_new, p_new = own_margins(work, I["new_inputs"])
    old_min = per_cmd.min().item()
    nonprim = m_new[v_new & ~p_new]
    new_nonprim_min = nonprim.min().item() if nonprim.numel() else float("inf")
    safe = min(old_min, new_nonprim_min)
    delta = c * safe
    gaps = m_new[v_new & p_new]
    info = dict(c=c, delta=delta, safe_bound=safe, old_min_margin=old_min,
                new_nonprim_min_margin=new_nonprim_min,
                new_prim_gap_q50=torch.quantile(gaps, 0.5).item(),
                new_prim_gap_q90=torch.quantile(gaps, 0.9).item(),
                predicted_share_of_primitive_slots=(gaps < delta).float().mean().item())
    return apply_edit(base, delta), info


def program2_cmd(a):
    """Continue the program session with its remaining checks (8 in total), then read test once."""
    prev = json.loads(Path(a.prev).read_text())
    left = MAX_CHECKS - prev["checks_used"]["program"]
    if left <= 0:
        raise SystemExit("No checks left in this session.")
    model, ck = load(a.ckpt)
    sp = splits()
    base = clone_state(model)
    I = given_knowledge(model, sp)
    chk = Checker(model, sp)
    new = []
    for c in a.cs[:left]:
        w, info = weight_program_v2(model, I, c)
        info["S_new"], info["S_old"] = chk(w)
        info["weights_changed"] = changed(w, base)
        print("program v2 check", info, flush=True)
        new.append(dict(info, version="v2", state=w))
    cands = [dict(c, version="v1") for c in prev["program_candidates"]] + new
    kept = keep(cands)
    if kept is None:
        state, cfg = base, "unchanged (no candidate met the retention rule)"
    else:
        if kept["version"] == "v1":
            kept = dict(kept, state=weight_program(model, I, kept["scale"])[0])
        state, cfg = kept["state"], {k: v for k, v in kept.items() if k != "state"}
        torch.save(dict(state=state, config=ck["config"], seed=ck["seed"]), a.out_ckpt)
    rep = dict(prev)
    rep["program_candidates"] = [{k: v for k, v in c.items() if k != "state"} for c in cands]
    rep["program"] = dict(kept=cfg, weights_changed=changed(state, base),
                          **{p: read(model, state, sp, p) for p in ("sel", "test")})
    r, b = rep["program"]["test"], rep["base"]["test"]
    rep["program"]["test_net_gain"] = (r["new"] - b["new"]) + (r["old"] - b["old"])
    rep["checks_used"] = dict(program=prev["checks_used"]["program"] + chk.used,
                              finetune=prev["checks_used"]["finetune"])
    Path(a.out).write_text(json.dumps(rep, indent=2))
    print("\n| Held-out test | jump compositions EM | old commands EM | weights changed | net gain |")
    print("|---|---:|---:|---:|---:|")
    print(f"| original | {b['new']:.1f}% | {b['old']:.1f}% | 0 | - |")
    for name, label in (("program", "weight program"), ("finetune", "fine-tuning, given rows")):
        x = rep[name]
        print(f"| {label} | {x['test']['new']:.1f}% | {x['test']['old']:.1f}% | "
              f"{x['weights_changed']:,} | {x['test_net_gain']:+.2f} |")
    print("checks used:", rep["checks_used"], " saved", a.out)


# ----------------------------------------------------------------------------- fine-tuning reference
def finetune(model, rows, mode, lr, steps):
    m = copy.deepcopy(model)
    for name, p in m.named_parameters():
        p.requires_grad_(mode == "full" or name in ("src_emb.weight", "tgt_emb.weight", "out_bias"))
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
    src, tgt = enc_src(rows).to(DEV), enc_tgt([interpret(r) for r in rows]).to(DEV)
    m.train()
    for _ in range(steps):
        logits = m(src, tgt[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1),
                               ignore_index=PAD)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    return clone_state(m)


# ----------------------------------------------------------------------------- run
class Checker:
    """A check returns S_new and S_old: inputs fixed minus inputs broken, vs. the base network."""

    def __init__(self, model, sp):
        self.net, self.sp, self.used = copy.deepcopy(model), sp, 0
        self.base = {k: correct(model, sp[k]) for k in ("new_check", "old_check")}

    def __call__(self, state):
        self.used += 1
        self.net.load_state_dict(state)
        out = []
        for k in ("new_check", "old_check"):
            now = correct(self.net, self.sp[k])
            out.append(sum(n and not b for n, b in zip(now, self.base[k]))
                       - sum(b and not n for n, b in zip(now, self.base[k])))
        return out


def keep(cands):
    ok = [c for c in cands if c["S_old"] >= RETENTION]
    return max(ok, key=lambda c: c["S_new"] + c["S_old"]) if ok else None


def read(model, state, sp, part):
    net = copy.deepcopy(model)
    net.load_state_dict(state)
    return dict(new=pct(correct(net, sp[f"new_{part}"])), old=pct(correct(net, sp[f"old_{part}"])))


def given_knowledge(model, sp):
    preds = greedy(model, sp["given_old"])
    return dict(
        rule="SCAN interpretation grammar (scan_data.interpret)",
        old_commands=sp["given_old"],
        old_answers=[interpret(c) for c in sp["given_old"]],
        old_predictions=preds,
        jump_row=("jump", interpret("jump")),
        # inputs generated from the grammar; their answers are never used by the program
        new_inputs=sp["new_check"][:256],
    )


def run_cmd(a):
    torch.manual_seed(0)
    model, ck = load(a.ckpt)
    sp = splits()
    base = clone_state(model)
    I = given_knowledge(model, sp)
    report = dict(ckpt=str(a.ckpt), seed=ck["seed"], retention=RETENTION)
    report["base"] = {p: read(model, base, sp, p) for p in ("sel", "test")}
    print("base", report["base"])

    chk = Checker(model, sp)
    prog = []
    for s in a.scales[:MAX_CHECKS]:
        w, info = weight_program(model, I, s)
        info["S_new"], info["S_old"] = chk(w)
        info["weights_changed"] = changed(w, base)
        print("program check", info, flush=True)
        prog.append(dict(info, state=w))
    report["program_candidates"] = [{k: v for k, v in c.items() if k != "state"} for c in prog]
    kp = keep(prog)

    ft_chk = Checker(model, sp)
    rows = I["old_commands"] + ["jump"]
    ft = []
    for mode in ("full", "embeddings"):
        for lr in (1e-4, 3e-4, 1e-3, 3e-3):  # 8 configurations, 8 checks
            w = finetune(model, rows, mode, lr, a.ft_steps)
            s_new, s_old = ft_chk(w)
            ft.append(dict(mode=mode, lr=lr, S_new=s_new, S_old=s_old, state=w))
            print(f"finetune check {mode} lr={lr}: S_new {s_new} S_old {s_old}", flush=True)
    kf = keep(ft)
    report["finetune_candidates"] = [{k: v for k, v in c.items() if k != "state"} for c in ft]

    for name, kept in (("program", kp), ("finetune", kf)):
        if kept is None:
            state, cfg = base, "unchanged (no candidate met the retention rule)"
        else:
            state, cfg = kept["state"], {k: v for k, v in kept.items() if k != "state"}
        report[name] = dict(kept=cfg, weights_changed=changed(state, base),
                            **{p: read(model, state, sp, p) for p in ("sel", "test")})
        if name == "program":
            torch.save(dict(state=state, config=ck["config"], seed=ck["seed"]), a.out_ckpt)
    for name in ("program", "finetune"):
        r, b = report[name]["test"], report["base"]["test"]
        report[name]["test_net_gain"] = (r["new"] - b["new"]) + (r["old"] - b["old"])
    report["checks_used"] = dict(program=chk.used, finetune=ft_chk.used)
    Path(a.out).write_text(json.dumps(report, indent=2))

    print("\n| Held-out test | jump compositions EM | old commands EM | weights changed | net gain |")
    print("|---|---:|---:|---:|---:|")
    b = report["base"]["test"]
    print(f"| original | {b['new']:.1f}% | {b['old']:.1f}% | 0 | - |")
    for name, label in (("program", "weight program"), ("finetune", "fine-tuning, given rows")):
        r = report[name]
        print(f"| {label} | {r['test']['new']:.1f}% | {r['test']['old']:.1f}% | "
              f"{r['weights_changed']:,} | {r['test_net_gain']:+.2f} |")
    print("saved", a.out)


def reuse_cmd(a):
    """Rerun the kept program (no new session) on another network vs. copying its fixed edit."""
    src, _ = load(a.src)
    dst, _ = load(a.dst)
    sp = splits()
    kept = json.loads(Path(a.results).read_text())["program"]["kept"]
    if not isinstance(kept, dict):
        raise SystemExit("No program was kept on the source network; nothing to reuse.")
    prog, arg = ((weight_program_v2, kept["c"]) if kept.get("version") == "v2"
                 else (weight_program, kept["scale"]))
    src_base, dst_base = clone_state(src), clone_state(dst)
    src_edit = prog(src, given_knowledge(src, sp), arg)[0]
    rerun = prog(dst, given_knowledge(dst, sp), arg)[0]
    copied = {k: dst_base[k] + (src_edit[k] - src_base[k]) for k in dst_base}
    out = {n: read(dst, s, sp, "test") for n, s in
           (("original", dst_base), ("rerun program", rerun), ("copied edit", copied))}
    print("| Other network, test | jump EM | old EM |\n|---|---:|---:|")
    for n, r in out.items():
        print(f"| {n} | {r['new']:.1f}% | {r['old']:.1f}% |")
    Path(a.out).write_text(json.dumps(out, indent=2))


def main():
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--layers", type=int, default=2, help="per side: 2 encoder + 2 decoder")
    t.add_argument("--out", default="runs/scan_seed0.pt")
    t.add_argument("--resume", action="store_true", help="continue from <out>.resume.pt")
    r = sub.add_parser("run")
    r.add_argument("--ckpt", default="runs/scan_seed0.pt")
    r.add_argument("--scales", type=float, nargs="+", default=[0.5, 0.25, 0.75, 0.1])
    r.add_argument("--ft-steps", type=int, default=100)
    r.add_argument("--out", default="runs/results_seed0.json")
    r.add_argument("--out-ckpt", default="runs/scan_seed0_programmed.pt")
    u = sub.add_parser("reuse")
    u.add_argument("--src", default="runs/scan_seed0.pt")
    u.add_argument("--dst", default="runs/scan_seed1.pt")
    u.add_argument("--results", default="runs/results_seed0_v2.json")
    u.add_argument("--out", default="runs/reuse_seed0_to_seed1.json")
    q = sub.add_parser("program2", help="continue the program session with its remaining checks")
    q.add_argument("--ckpt", default="runs/scan_seed0.pt")
    q.add_argument("--prev", default="runs/results_seed0.json")
    q.add_argument("--cs", type=float, nargs="+", default=[0.9, 0.75, 0.5, 0.25])
    q.add_argument("--out", default="runs/results_seed0_v2.json")
    q.add_argument("--out-ckpt", default="runs/scan_seed0_programmed.pt")
    a = p.parse_args()
    {"train": train_cmd, "run": run_cmd, "reuse": reuse_cmd, "program2": program2_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
