"""Fit span and write heads on frozen decoder states. Never ingest chat history."""
from unified import *
from examples import rows
from exercises import ITEMS,PLACES,WORDS,NAMES
from curriculum import FORMS
from governor import Governor
from engine import limits
import random,numpy as np
import mlx.optimizers as optim
from mlx.utils import tree_flatten
N=96

def examples(seed,count):
    r=random.Random(seed)
    tok=Tokenizer()
    data=[]
    def add(text,passage='',answer='',write=-1):
        p=tok.encode(passage)
        seq=[BOS,*p,USER,*tok.encode(text),ASSISTANT]
        if len(seq)>N: return
        a=b=0
        if answer:
            for form in (' '+answer,answer):
                ids=tok.encode(form)
                a=next((j+1 for j in range(len(p)-len(ids)+1) if p[j:j+len(ids)]==ids),0)
                if a:
                    b=a+len(ids)-1
                    break
            if not a: return
        data.append(seq+[0]*(N-len(seq))+[a,b,write])
    def word(): return ''.join(r.choices('abcdefgiloprstu',k=6))
    records=[json.loads(x) for x in (WORK.parent/'lang12/human.jsonl').read_text().splitlines()]
    records=records[::2] if seed==161 else records[1::2]; r.shuffle(records)
    for row in records:
        if row['source']!='squad': continue
        q,a=row['turns'][0]
        add(q,row['passage'],a)
        if len(data)>=count//5: break
    for _ in range(count//10):
        item=r.choice(ITEMS+WORDS)
        place=r.choice(PLACES)
        verb=r.choice(['put','left','hid','stored','keep','placed'])
        add(r.choice([f'I {verb} the {item} in the {place}.', f'My {item} is in the {place}.', f'My name is {r.choice(NAMES)}.', f'My favorite {item} is {place}.', f'{r.choice(NAMES)} lives in {place}.']),write=1)
        add(r.choice([f'{item} in the {place}',f'I want to put a {item} in the {place}.',f'I might go to the {place}.',f'Did I put the {item} in the {place}?',f'I am feeling {item}.',f'Where is the {item}?']),write=0)
    for k,p,e in rows(count//4,seed):
        add(p.format(**e),write=int(k.startswith('write:')))
    statements=[p for label,forms in FORMS.items() if not label.startswith('?') and label!='other' for p in forms]
    for _ in range(count//10):
        add(r.choice(statements).format(s=word(),v=word(),a=word()),write=1)
        add(r.choice(['{s} in {v}','{s} at the {v}','{s} of the {v}','tell me about {s}','explain {s} to me','{s} and {v}','I want a {s}','I am going to the {s}','{s} is not {v}','if I had a {s}','my {s}','can you show me {v}','{s} near {v}','do you know the {s}']).format(s=word(),v=word()),write=0)
    while len(data)<count:
        rel=r.choice(['location','name','color','owner','work','friend','parent'])
        a,b,c,d=[word() for _ in range(4)]
        pattern=r.choice(FORMS[rel])
        facts=[pattern.format(s=a,v=b,a=word()),pattern.format(s=c,v=d,a=word())]
        r.shuffle(facts)
        s=a if r.random()>.22 else word()
        q=r.choice(FORMS['?'+rel]).format(s=s,v=word(),a=word())+'?'
        add(q,'. '.join(facts)+'.',b if s==a else '')
    r.shuffle(data)
    return np.array(data[:count],dtype=np.int32)

def main():
    mx.random.seed(166)
    limits()
    gate=Governor()
    folder=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT/'foundation'
    if (folder/'ground.json').exists(): raise FileExistsError('Grounding head already trained here')
    net=decoder(folder,attach=False)
    head=Grounding()
    opt=optim.AdamW(.001)
    def loss(m,h,x):
        logits,w=m(h,x[:,:N])
        labels=x[:,-1]
        mask=labels<0
        span=nn.losses.cross_entropy(logits,x[:,N:N+2]).mean(1)
        write=nn.losses.cross_entropy(w,mx.maximum(labels,0))
        return mx.where(mask,span,write).mean()
    grad=nn.value_and_grad(head,loss)
    data=np.concatenate([examples(161,12288),examples(514,1024)])
    cache=np.empty((len(data),N,WIDTH),dtype=np.float16)
    for i in range(0,len(data),32):
        if not gate.wait(lambda:False): raise RuntimeError(gate.status())
        cache[i:i+32]=np.array(hidden(net,mx.array(data[i:i+32,:N]))[0])
    mx.clear_cache()
    report=[]
    rng=np.random.default_rng(611)
    for epoch in range(7):
        for idx in rng.permutation(12288).reshape(-1,64):
            if not gate.wait(lambda:False): raise RuntimeError(gate.status())
            l,g=grad(head,mx.array(cache[idx]),mx.array(data[idx]))
            opt.update(head,g)
            mx.eval(head.parameters(),opt.state,l)
        val=data[12288:]
        s,w=head(mx.array(cache[12288:]),mx.array(val[:,:N]))
        mask=val[:,-1]>=0
        ok=(np.array(s.argmax(-1))==val[:,N:N+2]).all(1)
        prob=np.array(mx.softmax(w,-1)[:,1])
        scores=dict(write_accuracy=float(((prob[mask]>.5)==val[mask,-1]).mean()),
                    positives=int((val[:,-1]==1).sum()),negatives=int((val[:,-1]==0).sum()),
                    false_writes=int(((prob>.8)&(val[:,-1]==0)).sum()),
                    span=float(ok[~mask].mean()))
        report.append(scores)
        print(epoch,scores,flush=True)
    path=folder/'ground.safetensors'
    head.save_weights(str(path))
    (folder/'ground.json').write_text(json.dumps(dict(sha256=digest(path),decoder=net.checksum,epochs=report,params=sum(p.size for k,p in tree_flatten(head.parameters()))),indent=2))
if __name__=='__main__': main()
