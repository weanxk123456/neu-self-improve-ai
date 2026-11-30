"""Separate official train/dev schemas, never expose reference solutions to Agent."""
import argparse
import hashlib
import json
import random
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path
from core import write_json
from proverqa import input_hash

REVISION = 'ae8a806c412c90088525d7bfba246e4572181848'
FILES = ['train/provergen-5000.json', 'dev/easy.json', 'dev/medium.json', 'dev/hard.json']


def download(relative, destination, revision):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        json.loads(destination.read_text(encoding='utf-8'))
        return
    url = f'https://huggingface.co/datasets/opendatalab/ProverQA/resolve/{revision}/{relative}'
    temp = destination.with_suffix('.download')
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={'User-Agent':'ProverQA-course-project/1.0'})
            with urllib.request.urlopen(req, timeout=90) as response:
                blob = response.read()
            json.loads(blob.decode('utf-8'))
            temp.write_bytes(blob)
            temp.replace(destination)
            return
        except Exception:
            temp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def canonical(context, question, options):
    if isinstance(options, str):
        options = [x.strip() for x in options.strip().splitlines() if x.strip()]
    if options not in (['A) True','B) False','C) Uncertain'], ['A) True','B) False']):
        raise ValueError(f'Unexpected label mapping: {options!r}')
    if not question.strip():
        raise ValueError('Empty question')
    # Empty premise sets exist in the official data; keep them unchanged.
    return f'Context:\n{context.strip()}\n\nQuestion: {question.strip()}\n\nOptions:\n'+'\n'.join(options)


def convert(row, index, split):
    if split == 'train':
        # instruction is the problem; output contains the gold reasoning and label.
        match = re.fullmatch(r'\s*Context:\s*(.*?)\n\s*Question:\s*(.*?)\n\s*Options:\s*(.*?)\s*',
                             row['instruction'], flags=re.S)
        if not match:
            raise ValueError(f'Unexpected instruction format in train row {index}')
        question = canonical(*match.groups())
        # Three official outputs contain literal newlines inside JSON strings.
        # strict=False accepts those control characters without guessing labels.
        label = json.loads(row['output'], strict=False)['answer'].strip().upper()
    else:
        question = canonical(row['context'], row['question'], row['options'])
        label = row['answer'].strip().upper()
    if label not in ('A','B','C') or f'{label})' not in question:
        raise ValueError(f'Invalid gold answer in {split}/{index}')
    return {'id':f'{split}_{index}', 'dataset':'ProverQA', 'source_split':split,
            'difficulty':split if split != 'train' else 'unknown',
            'question':question, 'answers':[label]}


def prepare(raw_dir, out, validation_size=200, seed=42, revision=REVISION, local_only=False):
    raw_dir, out = Path(raw_dir), Path(out)
    if out.exists():
        raise FileExistsError(f'{out} already exists. Reuse it, or choose a new --out; no overwrite.')
    if validation_size < 0:
        raise ValueError('validation_size must be nonnegative')
    raw, provenance = {}, []
    for relative in FILES:
        path = raw_dir / relative
        if not local_only:
            download(relative, path, revision)
        blob = path.read_bytes()
        raw[relative] = json.loads(blob)
        provenance.append({'file':relative,'sha256':hashlib.sha256(blob).hexdigest(),
                           'n':len(raw[relative])})
    evaluation = [convert(row, i, level) for level in ['easy','medium','hard']
                  for i,row in enumerate(raw[f'dev/{level}.json'])]
    if len(evaluation) != 1500 or len(raw[FILES[0]]) != 5000:
        raise ValueError('Expected official 5000 train + 1500 eval examples; verify source/version')
    eval_keys = {input_hash(row['question']) for row in evaluation}
    if len(eval_keys) != len(evaluation):
        raise ValueError('Duplicate eval questions found')
    training, seen, duplicates, overlap = [], set(), 0, 0
    for i, row in enumerate(raw[FILES[0]]):
        item = convert(row, i, 'train')
        key = input_hash(item['question'])
        if key in eval_keys:
            overlap += 1
            continue
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        training.append(item)
    if validation_size >= len(training):
        raise ValueError('Validation would consume the entire training set')
    random.Random(seed).shuffle(training)
    validation, training = training[:validation_size], training[validation_size:]
    out.mkdir(parents=True)
    for name, rows in [('train',training),('validation',validation),('eval',evaluation)]:
        with (out/f'{name}.jsonl').open('w',encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
    control_char_outputs = 0
    for row in raw[FILES[0]]:
        try:
            json.loads(row['output'])
        except json.JSONDecodeError:
            control_char_outputs += 1
    manifest = {'training_outputs_parsed_with_literal_control_characters': control_char_outputs, 'dataset':'opendatalab/ProverQA','paper':'https://arxiv.org/abs/2502.06563',
        'revision':revision,'source_mode':'local-unverified' if local_only else 'download-or-cached',
        'source_files':provenance,'seed':seed,'counts':{'train':len(training),'validation':len(validation),'eval':len(evaluation)},
        'train_label_counts':dict(Counter(x['answers'][0] for x in training)),
        'eval_by_difficulty':dict(Counter(x['difficulty'] for x in evaluation)),
        'removed_train_duplicates':duplicates,'removed_train_eval_overlap':overlap,
        'note':'validation is held out from official train; official dev is final eval'}
    write_json(out/'manifest.json',manifest)
    print(json.dumps(manifest,ensure_ascii=False,indent=2))
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-dir',help='Default: data/raw/proverqa/<revision>')
    p.add_argument('--out',default='data/proverqa')
    p.add_argument('--validation-size',type=int,default=200)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--revision',default=REVISION)
    p.add_argument('--local-only',action='store_true',help='Read local official files; do not download')
    a=p.parse_args()
    prepare(a.raw_dir or 'data/raw/proverqa/'+a.revision,a.out,a.validation_size,a.seed,a.revision,a.local_only)


if __name__=='__main__':
    main()
