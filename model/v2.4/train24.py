"""Fine-tune final assistant turns with replayable sampling and atomic checkpoints."""
import argparse, fcntl, json, math, random, shutil, signal, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
from checkpoint import digest,save,restore,publish
from engine import limits
from governor import Governor
from model import Decoder,VOCAB
from tokenizer import BOS,USER,ASSISTANT,EOS
from train import mains

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parents[1]/'work/lang24'
LEN=256

def read(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    groups={}
    for row in rows:
        ids=row['ids']; start=row['start']; source=row['source']
        if not isinstance(ids,list) or any(type(t) is not int or t<0 or t>=VOCAB for t in ids): raise ValueError('Invalid token ids')
        if type(start) is not int or not 1<=start<len(ids)-2 or len(ids)>LEN+1 or ids[0]!=BOS or ids[-1]!=EOS or ids[start-1]!=ASSISTANT: raise ValueError('Invalid example')
        controls=[t for t in ids if t in (BOS,USER,ASSISTANT,EOS)]
        if controls[0]!=BOS or controls[-1]!=EOS or controls[1:-1]!=[USER,ASSISTANT]*((len(controls)-2)//2): raise ValueError('Invalid conversation roles')
        boundaries=[i for i,t in enumerate(ids) if t in (USER,ASSISTANT,EOS)]
        if ids[1]!=USER or any(b-a<2 for a,b in zip(boundaries,boundaries[1:])): raise ValueError('Empty dialogue turn')
        if USER in ids[start:] or ASSISTANT in ids[start:]: raise ValueError('Target must be final answer')
        if source=='paired':
            alternate=row.get('alternate',[])
            if (not start+2<len(alternate)<=LEN+1 or row.get('alternate_start')!=start
                    or alternate[:start]!=ids[:start] or alternate[-1]!=EOS
                    or any(type(t) is not int or not 0<=t<VOCAB or t in (USER,ASSISTANT,BOS,EOS) for t in alternate[start:-1])
                    or alternate==ids):
                raise ValueError('Invalid counterfactual answer')
        groups.setdefault(source,[]).append(row)
    if not groups or any(not g for g in groups.values()): raise ValueError('Empty dataset')
    return groups

def tensors(row):
    ids=row['ids']; start=row['start']; n=len(ids)
    x=np.full((1,LEN+1),EOS,dtype=np.int32); x[0,:n]=ids
    w=np.zeros((1,LEN+1),dtype=np.float32); w[0,start:n]=1
    if row.get('all_turns'):
        assistant = False
        for i, token in enumerate(ids):
            if token == USER:
                assistant = False
            elif token == ASSISTANT:
                assistant = True
            elif assistant:
                w[0,i]=1
    return mx.array(x),mx.array(w)

def paired_tensors(row):
    x,w=tensors(row)
    if 'alternate' in row:
        alternative=dict(ids=row['alternate'],start=row['alternate_start'])
        y,v=tensors(alternative)
    else:
        y,v=x,w
    return mx.concatenate([x,y]),mx.concatenate([w,v]),mx.array('alternate' in row,dtype=mx.float32)

def answer_losses(net,x,w):
    logits,_=net(x[:,:-1])
    mask=w[:,1:]
    cross_entropy=nn.losses.cross_entropy(logits.astype(mx.float32),x[:,1:])
    return (cross_entropy*mask).sum(axis=1)/mx.maximum(mask.sum(axis=1),1)

def objective(net,x,w,paired,preference_weight=.30):
    good,wrong=answer_losses(net,x,w)
    return good+paired*preference_weight*nn.softplus(.25+good-wrong)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--resume',action='store_true'); p.add_argument('--steps',type=int)
    p.add_argument('--run',choices=('constraints','replay'),required=True)
    args=p.parse_args()
    replay=args.run=='replay'
    if args.steps is None:
        args.steps=400 if replay else 800
    learning_rate=8e-6 if replay else 3e-5
    preference_weight=.85 if replay else .30
    mixture=(.30,.30,.20,.20) if replay else (.45,.30,.15,.10)
    if args.steps<1 or args.steps%200: p.error('Use a positive multiple of 200')
    manifest=json.loads((WORK/'data24.json').read_text())
    for split in ('train','dev'):
        if digest(WORK/(split+'.jsonl'))!=manifest[split]['sha256']: raise ValueError('Data checksum mismatch: '+split)
    train=read(WORK/'train.jsonl'); dev=read(WORK/'dev.jsonl')
    if set(train)!=set(dev) or set(train)!={'paired','curated','human','code'}: raise ValueError('Unexpected training or validation source')
    if {r['group'] for rows in train.values() for r in rows} & {r['group'] for rows in dev.values() for r in rows}: raise ValueError('Train and dev groups overlap')
    run=WORK/('run-'+args.run); run.mkdir(exist_ok=True)
    spec=dict(train=digest(WORK/'train.jsonl'),dev=digest(WORK/'dev.jsonl'),
              files={p:digest(ROOT/p) for p in ('train24.py','model.py','tokenizer.py','vocab.json','config.json','checkpoint.py')},
              source=digest(ROOT.parent/'axiom23/foundation/model.safetensors'),steps=args.steps,seed=2404,run=args.run)
    lock=(run/'lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if shutil.disk_usage(WORK).free<4*2**30: raise ValueError('Need 4 GiB available')
    if not args.resume and list(run.glob('step-*.json')): raise ValueError('Existing run requires --resume')
    limits(); mx.set_default_device(mx.gpu); gate=Governor(timeout=90)
    if not gate.wait(lambda:False): raise RuntimeError(gate.status())
    net=Decoder('fp16'); net.load_weights(str(ROOT.parent/'axiom23/foundation/model.safetensors'))
    opt=optim.AdamW(learning_rate=learning_rate,betas=[.9,.95],weight_decay=.01); opt.init(net.trainable_parameters()); mx.eval(net.parameters(),opt.state)
    e=SimpleNamespace(net=net,opt=opt)
    state=[net.state,opt.state]; grad=nn.value_and_grad(net,lambda m,x,w,p:objective(m,x,w,p,preference_weight)*32)
    def update(x,w,p):
        value,g=grad(net,x,w,p); g=tree_map(lambda a:a/32,g); g,norm=optim.clip_grad_norm(g,1.)
        opt.update(net,g); return value/32,norm
    step=mx.compile(update,inputs=state,outputs=state)
    stop=False
    def ready():
        while not stop:
            if not mains():
                time.sleep(15)
                continue
            if gate.wait(lambda:stop): return True
            if not gate.status().get('available'): raise RuntimeError(gate.status())
        return False
    def evaluate():
        scores={}
        for name,rows in sorted(dev.items()):
            total=0.; weight=0; preferred=0; by_group={}
            for row in rows:
                if not ready(): raise InterruptedError('Stopped during validation')
                x,w,p=paired_tensors(row)
                n=int(w[0].sum().item())
                good,wrong=answer_losses(net,x,w).tolist()
                total+=good*n; weight+=n
                preferred+=int(good<wrong)
                by_group.setdefault(row['group'],[]).append(good<wrong)
            scores[name]=total/weight
            if name=='paired':
                scores['paired_correct']=preferred
                scores['paired_total']=len(rows)
                scores['both_correct']=sum(len(results)==2 and all(results) for results in by_group.values())
                scores['pair_groups']=len(by_group)
        return scores
    def halt(*_):
        nonlocal stop; stop=True
    signal.signal(signal.SIGINT,halt); signal.signal(signal.SIGTERM,halt)
    src=json.loads((ROOT.parent/'axiom23/foundation/meta.json').read_text())
    if spec['source']!=src['sha256']: raise ValueError('Source checkpoint checksum mismatch')
    if args.resume:
        meta=restore(run,e,spec); start=meta['step']; baseline=meta['baseline']
    else:
        start=0; baseline=evaluate(); meta=dict(spec=spec,step=0,params=net.count(),validation=[[0,baseline]],elapsed=0,pauses=0,baseline=baseline)
        print('baseline',json.dumps(baseline),flush=True)
    def export_candidate(at,metric):
        output=ROOT/f'candidate-{args.run}-{at}'
        candidate=dict(src,step=at,experiment='v2.4',sft24=dict(source=spec['source'],baseline=baseline,validation=metric,train_sha256=spec['train'],dev_sha256=spec['dev'],mixture=args.run))
        if output.exists():
            existing=json.loads((output/'meta.json').read_text())
            if existing['step']!=at or existing.get('sft24')!=candidate['sft24'] or existing['sha256']!=digest(output/'model.safetensors'):
                raise ValueError('Existing candidate does not match the resumed run')
        else:
            publish(output,e,candidate)
    if args.resume and start and start%200==0:
        # An interruption during validation can leave a valid optimizer save without an export.
        previous=next((v for k,v in reversed(meta['validation']) if k==start),None)
        metric=previous if previous is not None else evaluate()
        if previous is None:
            meta['validation'].append([start,metric])
            save(run,e,meta)
        export_candidate(start,metric)
    started=time.monotonic(); elapsed=meta['elapsed']
    last=start
    try:
        for i in range(start,args.steps):
            if not ready(): break
            rng=random.Random(2404+i)
            name=rng.choices(('paired','curated','human','code'),weights=mixture,k=1)[0]
            row=train[name][rng.randrange(len(train[name]))]
            x,w,p=paired_tensors(row); val,norm=step(x,w,p); mx.eval(val,norm,net.parameters(),opt.state)
            if not math.isfinite(val.item()+norm.item()): raise ArithmeticError('Nonfinite loss')
            last=i+1
            if last%100==0: print('step',last,'loss',val.item(),'elapsed',round(time.monotonic()-started+elapsed),flush=True)
            if last%200==0:
                meta.update(step=last,elapsed=elapsed+time.monotonic()-started,pauses=gate.pauses)
                save(run,e,meta)
                metric=evaluate(); print('validation',last,json.dumps(metric),flush=True)
                meta['validation'].append([last,metric])
                export_candidate(last,metric)
    except InterruptedError:
        stop=True
    finally:
        if last>start and int(opt.step.item())==last:
            meta.update(step=last,elapsed=elapsed+time.monotonic()-started,pauses=gate.pauses)
            save(run,e,meta)
    print('Paused at step '+str(last) if stop else 'done',flush=True)
if __name__=='__main__': main()
