"""One deterministic pass. Saving is atomic at a step boundary."""
import argparse,fcntl,json,math,os,shutil,signal,subprocess,time
from pathlib import Path
import numpy as np
from engine import Engine,limits,mx
from checkpoint import save,restore,digest,publish,atomic_json
from governor import Governor
from model import CONTEXT,VOCAB,loss
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parents[1]/'work/lang17'
TARGET=250_000_000
STEPS=math.ceil(TARGET/CONTEXT)
def load(path):
    x=np.load(path,mmap_mode='r')
    if x.dtype!=np.int32 or x.ndim!=1 or x.min()<0 or x.max()>=VOCAB:
        raise ValueError(f'Invalid token stream {path}')
    return x
def rate(i,n):
    warm=min(1200,max(2,n//20))
    p=max(0,(i-warm)/(n-warm))
    return .00045*min(1,(i+1)/warm)*(.1+.9*(.5+.5*math.cos(math.pi*p)))
def mains():
    s=subprocess.run(['/usr/bin/pmset','-g','batt'],capture_output=True,text=True,timeout=4)
    return s.returncode==0 and 'AC Power' in s.stdout.splitlines()[0]
def block(a,i):
    lo=i*CONTEXT
    return a[None,lo:lo+CONTEXT+1]
def evaluate(net,val,n):
    checks=np.linspace(0,(len(val)-1)//CONTEXT-1,n,dtype=int)
    metric=float(np.mean([loss(net,mx.array(block(val,i))).item() for i in checks]))
    if not math.isfinite(metric): raise ArithmeticError('Nonfinite validation metric')
    return metric

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--trial',action='store_true',help='32-update systems test on old fixtures')
    p.add_argument('--until',type=int)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    n=32 if args.trial else STEPS
    end=args.until or n
    if not 1<=end<=n: p.error('Out-of-range stop point')
    run=WORK/('pilot-run' if args.trial else 'run')
    run.mkdir(exist_ok=True)
    export=WORK/'pilot-model' if args.trial else ROOT/'foundation'
    if export.exists(): p.error('Export already exists')
    lock=(run/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stopped=False
    def interrupt(*_):
        nonlocal stopped
        stopped=True
    for sig in [signal.SIGINT,signal.SIGTERM]: signal.signal(sig,interrupt)
    if args.trial:
        trainpath,valpath=[WORK.parent/'lang13'/(k+'16384.npy') for k in ('train','val')]
    else:
        trainpath,valpath=[WORK/'data'/(k+'.npy') for k in ('train','dev')]
    train,dev=load(trainpath),load(valpath)
    if len(train)<n*CONTEXT+1 or len(dev)<8*CONTEXT+1: p.error('Incomplete data')
    spec=dict(seed=1701,context=CONTEXT,total=n,train=digest(trainpath),dev=digest(valpath),
              hashes={p:digest(ROOT/p) for p in ('config.json','model.py','engine.py','train.py','tokenizer.py','vocab.json','checkpoint.py')})
    if not args.resume and list(run.glob('step-*')): p.error('Pass --resume to continue the existing run')
    if shutil.disk_usage(WORK).free<5*2**30: p.error('Need 5 GiB free to start')
    limits()
    gate=Governor(timeout=90)
    if not gate.wait(lambda:stopped): raise RuntimeError(gate.status())
    mx.set_default_device(mx.gpu)
    e=Engine(seed=spec['seed'])
    if args.resume:
        meta=restore(run,e,spec)
    else:
        meta=dict(spec=spec,step=0,params=e.net.count(),validation=[[0,evaluate(e.net,dev,8)]],elapsed=0,pauses=0)
    start=meta['step']
    if start>end: p.error('Target before checkpoint')
    t=time.monotonic()
    elapsed=meta['elapsed']
    pauses=meta['pauses']
    last=start
    def update(state):
        meta.update(step=last,elapsed=elapsed+time.monotonic()-t,pauses=pauses+gate.pauses,
                    peak_mib=max(meta.get('peak_mib',0),mx.get_peak_memory()/2**20))
        event=dict(state=state,step=last,total=n,tokens=last*CONTEXT,
                   validation=meta['validation'][-1],elapsed=round(meta['elapsed'],2),
                   peak_mib=round(meta['peak_mib']),tokens_s=round((last-start)*CONTEXT/max(.001,time.monotonic()-t)),
                   thermal=gate.status().get('thermal'),unix=time.time())
        atomic_json(run/'progress.json',event)
        print(json.dumps(event),flush=True)
    def persist():
        if getattr(e,'last_good',-1)!=last:
            save(run,e,meta)
    update('starting')
    next_power=0
    for i in range(start,end):
        if stopped or (run/'pause').exists(): break
        if time.monotonic()>=next_power:
            if shutil.disk_usage(WORK).free<3*2**30: break
            while not mains():
                update('waiting for AC')
                persist()
                if stopped or (run/'pause').exists(): break
                time.sleep(20)
            next_power=time.monotonic()+15
        if stopped or (run/'pause').exists(): break
        if not gate.wait(lambda:stopped or (run/'pause').exists()):
            if stopped or (run/'pause').exists() or not gate.status().get('available'): break
            update('waiting for pressure to clear')
            persist()
            while not gate.wait(lambda:stopped or (run/'pause').exists()):
                if stopped or (run/'pause').exists() or not gate.status().get('available'): break
            if gate.status()['paused'] or stopped or (run/'pause').exists(): break
        value=e.step(block(train,i),rate(i,n))
        last=i+1
        if last%100==0 or last==start+1: update('training')
        if last%2000==0 or last==n or last in (16,500,1000):
            metric=evaluate(e.net,dev,8)
            meta['validation'].append([last,metric])
            update('evaluated')
            if last>=2000 and metric>min(m for _,m in meta['validation'])+1:
                raise ArithmeticError('Validation divergence. Prior checkpoint preserved.')
        if last%1000==0 or last in (16,500,end):
            update('saving')
            persist()
        if not args.trial and (last in (1000,12000,30000,60000,90000)):
            publish(WORK/f'model{last}',e,meta)
    update('exporting' if last==n else 'paused')
    persist()
    if last==n:
        publish(export,e,meta)
        update('complete')
    return 0 if last==end else 2
if __name__=='__main__': raise SystemExit(main())
