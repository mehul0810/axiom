"""Rank checkpoints by held-out constraint behavior and replay retention."""
from pathlib import Path
import json

def score(base, dev):
    ratio = sum(weight * dev[name]/base[name] for name,weight in
                {'curated': .45,'paired': .35,'human': .10,'code': .10}.items())
    preference_gain = (dev['both_correct']-base['both_correct'])/dev['pair_groups']
    retained = all(dev[name]<=1.08*base[name] for name in ('human','code'))
    eligible = retained and dev['both_correct']>=base['both_correct']
    return not eligible, ratio-.08*preference_gain

def main():
    result=[]
    for path in Path(__file__).resolve().parent.glob('candidate-*/meta.json'):
        info=json.loads(path.read_text())['sft24']
        result.append((*score(info['baseline'],info['validation']),path.parent.name,info['validation']))
    for failed,objective,name,metrics in sorted(result):
        print(f'{name} score={objective:.5f} retention_guard={not failed} {json.dumps(metrics,sort_keys=True)}')
    if result:
        print('Diagnostic candidate:',min(result)[2])

if __name__=='__main__':
    main()
