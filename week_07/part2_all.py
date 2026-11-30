"""Run/continue four matched ProverQA evaluations and a fresh task-specific training."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from run_proverqa import parser as task_parser, experiment_config


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--part1',required=True,help='Part 1 adapter_final directory, not the base model')
    p.add_argument('--out',default='runs/proverqa_part2')
    p.add_argument('--data-dir',default='data/proverqa')
    p.add_argument('--model',default='Qwen/Qwen2.5-7B-Instruct')
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--group',type=int,default=4)
    p.add_argument('--turns',type=int,default=3)
    p.add_argument('--context',type=int,default=4096)
    p.add_argument('--max-new',type=int,default=256)
    p.add_argument('--save-every',type=int,default=10)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--four-bit',action='store_true')
    p.add_argument('--per-level',type=int,help='Smoke only: evaluate N questions per difficulty')
    a=p.parse_args()
    if not (Path(a.part1)/'adapter_config.json').is_file() or not (Path(a.part1)/'adapter_model.safetensors').is_file():
        p.error('--part1 must contain adapter_config.json and adapter_model.safetensors')
    out=Path(a.out)
    data=Path(a.data_dir)
    common=['--model',a.model,'--turns',str(a.turns),'--context',str(a.context),
            '--max-new',str(a.max_new),'--seed',str(a.seed)]
    if a.four_bit:
        common+=['--four-bit']
    def launch(arguments):
        print('\nRUN:',sys.executable,'run_proverqa.py',*arguments,flush=True)
        subprocess.run([sys.executable,'-u','run_proverqa.py',*arguments],check=True)
    def evaluate(mode,label,adapter=None):
        cmd=['evaluate','--mode',mode,'--label',label,'--data',str(data/'eval.jsonl'),
             '--out',str(out/label),'--resume-eval',*common]
        if adapter:
            cmd+=['--adapter',str(adapter)]
        if a.per_level:
            cmd+=['--per-level',str(a.per_level)]
        launch(cmd)
    evaluate('direct','direct')
    evaluate('agentflow','agentflow')
    evaluate('flow-grpo','part1',a.part1)
    train_dir=out/'train_part2'
    train_cmd=['train','--data',str(data/'train.jsonl'),'--heldout',str(data/'eval.jsonl'),
        '--validation',str(data/'validation.jsonl'),'--out',str(train_dir),
        '--steps',str(a.steps),'--group',str(a.group),'--save-every',str(a.save_every),*common]
    if train_dir.exists():
        saved=train_dir/'experiment.json'
        expected=experiment_config(task_parser().parse_args(train_cmd))
        if not saved.is_file() or json.loads(saved.read_text())!=expected:
            raise ValueError('Existing training config differs; choose a new --out')
        if not (train_dir/'status.json').is_file() or not (train_dir/'adapter_final/adapter_model.safetensors').is_file():
            raise RuntimeError('Training was interrupted. No automatic optimizer resume. '
                'Warm-start a NEW run with --adapter checkpoint, or choose a new pipeline --out. '
                'Completed inference directories can be reused with individual evaluate commands.')
        print('Reusing completed Part 2 training',flush=True)
    else:
        # No --adapter: Part 2 starts from the base, never overwrites Part 1.
        launch(train_cmd)
    status=json.loads((train_dir/'status.json').read_text())
    if status['optimizer_updates']==0:
        raise RuntimeError('Part 2 had zero optimizer updates. Inspect train.jsonl; do not report successful tuning.')
    evaluate('flow-grpo','part2',train_dir/'adapter_final')
    subprocess.run([sys.executable,'summarize_proverqa.py',*[str(out/x) for x in ['direct','agentflow','part1','part2']]],check=True)


if __name__=='__main__':
    main()
