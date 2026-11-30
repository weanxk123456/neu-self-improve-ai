"""Part 2 task entry point: shared prompts, strict labels, complete eval and resume."""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from core import write_json
from proverqa import DIRECT, GENERATOR, PLANNER, REASONER, VERIFIER, LogicAgent, LabelJudge, extract_label, load_rows
from run import parser as base_parser


def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def experiment_config(args):
    config={k:v for k,v in vars(args).items() if k not in ('resume_eval','out')}
    # Hash actual task data and adapter bytes, preventing stale results on overwritten files.
    config['data_sha256']=file_hash(args.data)
    config['prompt_sha256']=hashlib.sha256('\n'.join([DIRECT,PLANNER,REASONER,VERIFIER,GENERATOR]).encode()).hexdigest()
    config['code_sha256']={name:file_hash(Path(__file__).with_name(name)) for name in
        ['model.py','proverqa.py','train.py','run_proverqa.py']}
    if args.adapter:
        folder=Path(args.adapter)
        files=[folder/'adapter_config.json',folder/'adapter_model.safetensors']
        if not all(p.is_file() for p in files):
            raise ValueError('Expected adapter_config.json and adapter_model.safetensors in --adapter')
        config['adapter_sha256']={p.name:file_hash(p) for p in files}
    if args.command == 'train':
        config['heldout_sha256']=file_hash(args.heldout)
        if args.validation:
            config['validation_sha256']=file_hash(args.validation)
    return config


def select_rows(args):
    rows=load_rows(args.data)
    if args.per_level:
        counts=defaultdict(int)
        selected=[]
        for row in rows:
            level=row['difficulty']
            if counts[level] < args.per_level:
                selected.append(row)
                counts[level]+=1
        rows=selected
    return rows


def restore_predictions(path, rows):
    """Recover the longest valid prefix. Only an incomplete final line can be dropped."""
    if not path.exists():
        return []
    records=[]
    lines=path.read_bytes().splitlines(keepends=True)
    for i,line in enumerate(lines):
        try:
            record=json.loads(line)
        except ValueError:
            if i != len(lines)-1:
                raise ValueError('Corrupt predictions before last line; refusing resume')
            break
        if len(records)>=len(rows):
            raise ValueError('More predictions than evaluation examples')
        row=rows[len(records)]
        if record.get('id')!=row['id'] or record.get('question')!=row['question'] or record.get('answers')!=row['answers']:
            raise ValueError('Prediction prefix does not match current evaluation set')
        score=LabelJudge().score(row['question'],record['prediction'],row['answers'])
        if record.get('score')!=score or record.get('parsed_label')!=extract_label(record['prediction']) or record.get('difficulty')!=row['difficulty']:
            raise ValueError('Cached score inconsistent with answer parser')
        records.append(record)
    # Write only after validating the complete prefix; preserve file on errors.
    temp=path.with_suffix('.recovering')
    with temp.open('wb') as f:
        for record in records:
            f.write(json.dumps(record,ensure_ascii=False).encode()+b'\n')
    temp.replace(path)
    return records


def metrics(args, records, config):
    groups=defaultdict(list)
    for r in records:
        groups[r['difficulty']].append(r)
    def summarize(items):
        return {'n':len(items),'correct':sum(int(x['score']) for x in items),
                'accuracy_percent':100*sum(x['score'] for x in items)/len(items),
                'invalid_count':sum(x['parsed_label'] is None for x in items)}
    return {'dataset':'ProverQA','label':args.label,'mode':args.mode,'judge':'label_accuracy',
            'model':args.model,'adapter':args.adapter,'data_sha256':config['data_sha256'],
            'complete':True,'evaluation_id_sha256':hashlib.sha256(json.dumps([r['id'] for r in records]).encode()).hexdigest(),
            'subset':bool(args.per_level),**summarize(records),
            'by_difficulty':{k:summarize(v) for k,v in groups.items()}}


def evaluate(args):
    rows=select_rows(args)
    config=experiment_config(args)
    out=Path(args.out)
    if out.exists():
        if not args.resume_eval:
            raise FileExistsError(f'{out}: use --resume-eval or a new output directory')
        if not (out/'experiment.json').exists() or json.loads((out/'experiment.json').read_text())!=config:
            raise ValueError('Resume configuration/data/adapter differs from saved experiment')
    else:
        out.mkdir(parents=True)
        write_json(out/'config.json',vars(args))
        write_json(out/'experiment.json',config)
    records=restore_predictions(out/'predictions.jsonl',rows)
    if len(records)<len(rows):
        from model import LocalModel
        model=LocalModel(args.model,args.context,args.max_new,args.adapter,four_bit=args.four_bit)
        model.protect_task=True
        agent=LogicAgent(model,args.turns)
        with (out/'predictions.jsonl').open('a',encoding='utf-8') as f:
            for row in rows[len(records):]:
                trace=None
                if args.mode=='direct':
                    prediction=model.generate(DIRECT,row['question'],adapter=False)[0]
                else:
                    trace=agent.run(row['question'],planner_adapter=args.mode=='flow-grpo')
                    prediction=trace.answer
                record={**row,'prediction':prediction,'parsed_label':extract_label(prediction),
                    'score':LabelJudge().score(row['question'],prediction,row['answers']),
                    'trajectory':trace.to_dict() if trace else None}
                f.write(json.dumps(record,ensure_ascii=False)+'\n')
                f.flush()
                records.append(record)
                print(f'[{len(records)}/{len(rows)}] {row["id"]} pred={record["parsed_label"]} score={record["score"]}',flush=True)
    result=metrics(args,records,config)
    write_json(out/'metrics.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


def parser():
    p=base_parser()
    p.description=__doc__
    p.set_defaults(data=None,heldout='data/proverqa/eval.jsonl',
        context=4096,max_new=256,search='none',judge='label',out='runs/proverqa_train')
    for action in p._actions:
        if action.dest=='search':
            action.choices=['none']
        if action.dest=='judge':
            action.choices=['label']
    p.add_argument('--validation',default='data/proverqa/validation.jsonl',help='Held-out from train, never optimized')
    p.add_argument('--task',choices=['proverqa'],default='proverqa')
    p.add_argument('--label',default='part2',choices=['direct','agentflow','part1','part2'])
    p.add_argument('--resume-eval',action='store_true')
    p.add_argument('--per-level',type=int,help='Smoke only: fixed first N rows per difficulty; omit for full eval')
    p.add_argument('--example-id',help='For demo: ID in --data; otherwise use --question')
    return p


def main():
    p=parser()
    a=p.parse_args()
    if a.data is None:
        a.data='data/proverqa/train.jsonl' if a.command=='train' else 'data/proverqa/eval.jsonl'
    if a.limit is not None:
        p.error('Use --per-level for balanced evaluation subsets; --limit is disabled here')
    if a.per_level is not None and a.per_level<1:
        p.error('--per-level must be positive')
    if a.turns<1 or a.save_every<1:
        p.error('--turns and --save-every must be positive')
    if a.command!='train':
        if a.mode=='flow-grpo' and not a.adapter:
            p.error('--mode flow-grpo requires --adapter')
        if a.mode!='flow-grpo' and a.adapter:
            p.error('Only flow-grpo inference uses --adapter')
        if (a.mode=='direct' and a.label!='direct') or (a.mode=='agentflow' and a.label!='agentflow') or (a.mode=='flow-grpo' and a.label not in ('part1','part2')):
            p.error('--label must match --mode: direct/direct, agentflow/agentflow, flow-grpo/part1 or part2')
    if a.search!='none' or a.judge!='label':
        p.error('ProverQA uses offline reasoning and label scoring; do not pass --search/--judge')
    if a.command=='train' and a.per_level:
        p.error('--per-level applies to evaluation only')
    from transformers import set_seed
    random.seed(a.seed)
    set_seed(a.seed)
    if a.command=='train':
        from train import train
        train(a)
    elif a.command=='evaluate':
        evaluate(a)
    else:
        from model import LocalModel
        model=LocalModel(a.model,a.context,a.max_new,a.adapter,four_bit=a.four_bit)
        model.protect_task=True
        question=a.question
        if a.example_id:
            matches=[x for x in load_rows(a.data) if x['id']==a.example_id]
            if len(matches)!=1:
                raise ValueError('Example ID not found')
            question=matches[0]['question']
        if a.mode=='direct':
            answer=model.generate(DIRECT,question)[0]
        else:
            answer=LogicAgent(model,a.turns).run(question,a.mode=='flow-grpo',verbose=True).answer
        print('Raw final:',answer,'\nParsed label:',extract_label(answer))


if __name__=='__main__':
    main()
