"""Report four experimental labels, including per-difficulty and invalid outputs."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('directories',nargs='+')
    a=p.parse_args()
    configs=[json.loads((Path(d)/'experiment.json').read_text()) for d in a.directories]
    fields=['model','context','max_new','turns','seed','four_bit','prompt_sha256','code_sha256']
    protocols=[json.dumps({k:c[k] for k in fields},sort_keys=True) for c in configs]
    if len(set(protocols))!=1:
        raise ValueError('Different model, prompts, code or generation budget; not a matched comparison')
    rows=[json.loads((Path(d)/'metrics.json').read_text()) for d in a.directories]
    if len({(r['data_sha256'],r['evaluation_id_sha256']) for r in rows})!=1:
        raise ValueError('Cannot compare different data/evaluation IDs')
    print('| Method | N | Accuracy (%) | Easy | Medium | Hard | Invalid |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for r in rows:
        levels=[f'{r["by_difficulty"][x]["accuracy_percent"]:.2f}' if x in r['by_difficulty'] else 'N/A' for x in ['easy','medium','hard']]
        print(f'| {r["label"]} | {r["n"]} | {r["accuracy_percent"]:.2f} | '+ ' | '.join(levels)+f' | {r["invalid_count"]} |')
    if any(r['subset'] for r in rows):
        print('WARNING: subset/smoke evaluation; not the full 1500-example benchmark.')


if __name__=='__main__':
    main()
