"""Token-level clipped PPO on a LoRA language model; game return is terminal reward."""
import argparse
import json
import random
from pathlib import Path
import torch
from torch import nn
from torch.distributions import Categorical
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from weight_game import description, reward

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--tiny", action="store_true", help="offline random miniature Qwen for debugging")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("runs/wsp-trainer"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.steps < 1 or args.batch < 2:
        p.error("Use at least one step and two sampled networks per batch")
    if args.out.exists() and any(args.out.iterdir()):
        p.error("Choose an empty output directory to preserve the earlier run")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    if args.tiny:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        base = Qwen2ForCausalLM(Qwen2Config(vocab_size=256, hidden_size=32, intermediate_size=64,
                                            num_hidden_layers=1, num_attention_heads=4,
                                            num_key_value_heads=2))
        encode = lambda s: list(s.encode("ascii"))
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
        encode = lambda s: tok.encode(s, add_special_tokens=False)
        base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    codes = [encode(str(i)) for i in range(9)]
    if any(len(c) != 1 for c in codes) or len({c[0] for c in codes}) != 9:
        raise ValueError("Tokenizer must have nine distinct single-token digits")
    alphabet = torch.tensor([c[0] for c in codes], device=device)
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.,
                           target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")).to(device)
    model.eval()  # Disable dropout; gradients remain enabled during PPO.
    critic = nn.Linear(base.config.hidden_size, 1).to(device)
    params = [v for v in model.parameters() if v.requires_grad] + list(critic.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0)
    tasks = json.loads((HERE / "tasks.json").read_text())

    def sample(task, batch):
        prefix = torch.tensor(encode(description(task)), device=device).expand(batch, -1)
        tokens = prefix
        actions, logs, values = [], [], []
        cache = None
        for _ in range(12):
            out = model(input_ids=tokens, past_key_values=cache, use_cache=True, output_hidden_states=True)
            dist = Categorical(logits=out.logits[:, -1, alphabet].float())
            action = dist.sample()
            actions.append(action)
            logs.append(dist.log_prob(action))
            values.append(critic(out.hidden_states[-1][:, -1].float()).squeeze(-1))
            cache = out.past_key_values
            tokens = alphabet[action][:, None]
        return prefix, *(torch.stack(seq, dim=1) for seq in (actions, logs, values))

    for step in range(args.steps):
        task = rng.choice(tasks["train"])
        seeds = rng.sample(range(1_000_000), 4)
        with torch.no_grad():
            prefix, actions, old_logp, old_value = sample(task, args.batch)
            returns = torch.tensor([reward(task, row, seeds) for row in actions.tolist()],
                                   device=device, dtype=torch.float32)[:, None]
            advantage = returns - old_value  # Terminal reward, gamma=1, Monte Carlo.
        seq = torch.cat([prefix, alphabet[actions]], dim=1)
        adapter = next(v for n, v in model.named_parameters() if "lora_B" in n)
        before = adapter.detach().clone()
        for _ in range(2):  # Two PPO epochs on the same frozen on-policy batch.
            out = model(input_ids=seq, use_cache=False, output_hidden_states=True)
            positions = slice(prefix.shape[1] - 1, -1)
            dist = Categorical(logits=out.logits[:, positions, :].index_select(-1, alphabet).float())
            value = critic(out.hidden_states[-1][:, positions].float()).squeeze(-1)
            ratio = (dist.log_prob(actions) - old_logp).exp()
            policy_loss = -torch.minimum(ratio*advantage, ratio.clamp(.8, 1.2)*advantage).mean()
            value_loss = (value - returns).square().mean()
            loss = policy_loss + .5*value_loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite PPO loss")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
        delta = (adapter.detach() - before).abs().max().item()
        if not delta > 0:
            raise RuntimeError("No observed LoRA update")
        record = dict(step=step+1, task=task["name"], seeds=seeds, actions=actions.tolist(),
                      returns=returns.flatten().tolist(), policy_loss=policy_loss.item(),
                      value_loss=value_loss.item(), lora_max_delta=delta)
        with (args.out / "train.jsonl").open("a") as f:
            print(json.dumps(record), file=f)
        print(json.dumps(record), flush=True)
    model.save_pretrained(args.out / "adapter")
    torch.save(critic.state_dict(), args.out / "critic.pt")
    report = dict(model="random-tiny-qwen" if args.tiny else args.model, seed=args.seed,
                  steps=args.steps, batch=args.batch, ppo_epochs=2, evaluation={})
    with torch.no_grad():
        for task in tasks["eval"]:
            _, actions, _, _ = sample(task, args.batch)
            report["evaluation"][task["name"]] = [
                reward(task, row, range(1_000_000, 1_000_016)) for row in actions.tolist()]
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
