"""One fixed-budget adapter fit. Store no new copy of the frozen generator."""
import json
from pathlib import Path
from random import Random
import tempfile

from axiom_resources import Planner, model_session
from evals.nano12_controls import save
from model.nano import __main__ as nano
from model.nano11.sources import digest
from . import prepare, router, runtime

SEED, EPOCHS, BATCH = 230317, 16, 128


def fit_decoders(rows):
    states, results = {}, {}
    for name, module in runtime.SPECIALISTS.items():
        state = module.fit(rows["train"][name])
        if any(module.predict(state,q)!=a for _,q,a in rows["train"][name]):
            raise ValueError("Inconsistent "+name+" semantics")
        states[name] = state
        dev = rows["dev"][name]
        results[name] = dict(keys=len(state),correct=sum(module.predict(state,q)==a for _,q,a in dev),
                             total=len(dev))
    return states,results


def encode(mx,language,planner,group):
    tok = nano.Tokenizer()
    entries = []
    for i,name in enumerate(router.ROUTES):
        for item in group[name]:
            q = item if name=="inherit" else item[1]
            entries.append((nano.prompt_ids(tok,q,384),i))
    entries.sort(key=lambda r:len(r[0]))
    blocks = []
    pos = 0
    while pos<len(entries):
        batch = []
        while pos<len(entries) and len(batch)<32 and (1+len(batch))*len(entries[pos][0])<=4096:
            batch.append(entries[pos][0])
            pos += 1
        if len(blocks)%32==0:
            planner.before_load()
        x = router.features(mx,language,batch)
        mx.eval(x)
        blocks.append(x)
    return mx.concatenate(blocks),mx.array([label for _,label in entries])


def fit_router(mx,planner,rows,sha):
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    parent = runtime.generator
    language = parent.apple.language(parent.EXPORT/parent.WEIGHTS,sha)
    print("Encoding frozen Nano prompt states",flush=True)
    x,y = encode(mx,language,planner,rows["train"])
    v,t = encode(mx,language,planner,rows["dev"])
    mx.eval(x,y,v,t)
    del language
    mx.random.seed(SEED)
    net = router.head()
    optimizer = optim.AdamW(learning_rate=0.001,weight_decay=0.01)
    def loss(model,inputs,labels):
        return nn.losses.cross_entropy(model(inputs),labels,reduction="mean")
    gradients = nn.value_and_grad(net,loss)
    order = list(range(len(y)))
    rng = Random(SEED)
    start = loss(net,x,y).item()
    for epoch in range(EPOCHS):
        planner.before_load()
        rng.shuffle(order)
        for offset in range(0,len(order),BATCH):
            indices = mx.array(order[offset:offset+BATCH])
            _,grad = gradients(net,x[indices],y[indices])
            optimizer.update(net,grad)
            mx.eval(net.parameters(),optimizer.state)
        if (epoch+1)%4==0:
            print("Epoch",epoch+1,"train loss",loss(net,x,y).item(),flush=True)
    net.eval()
    last = loss(net,x,y).item()
    if not 0<=last<start<100:
        raise ValueError("No valid learning signal")
    counts = {k:{name:0 for name in router.ROUTES} for k in router.ROUTES}
    correct = 0
    for label,prediction in zip(t.tolist(),mx.argmax(net(v),axis=1).tolist(),strict=True):
        counts[router.ROUTES[label]][router.ROUTES[prediction]] += 1
        correct += label==prediction
    params = sum(p.size for _,p in tree_flatten(net.parameters()))
    if correct < len(t)*0.95 or params!=82309:
        raise ValueError("Failed routing development check")
    return net,dict(train=len(y),dev=len(t),correct=correct,confusion=counts,params=params,
                    seed=SEED,epochs=EPOCHS,batch=BATCH,initial_loss=start,final_loss=last)


def main():
    if runtime.PIN.exists() or runtime.FIT.exists():
        raise FileExistsError("Use a new experiment for another fit")
    rows,meta = prepare.read()
    start = runtime.identity()
    trainer = digest(Path(__file__))
    states,metrics = fit_decoders(rows)
    print("Decoder development",metrics,flush=True)
    planner = Planner("eco")
    with tempfile.TemporaryDirectory(dir=prepare.RUN) as tmp:
        folder = Path(tmp)/"fit"
        folder.mkdir()
        save(folder/runtime.FILES[1],states)
        with model_session("training",planner=planner):
            import mlx.core as mx
            mx.set_default_device(mx.gpu)
            net,summary = fit_router(mx,planner,rows,start["parent"])
            net.save_weights(str(folder/runtime.FILES[0]))
        print("Router development",summary,flush=True)
        if start!=runtime.identity() or trainer!=digest(Path(__file__)) or meta!=prepare.read()[1]:
            raise ValueError("Changed training inputs")
        files = {name:digest(folder/name) for name in runtime.FILES}
        folder.rename(runtime.FIT)
    save(runtime.PIN,dict(identity=start,trainer=trainer,data=meta,files=files,router=summary,specialists=metrics))
    runtime.verify()


if __name__=="__main__":
    main()
