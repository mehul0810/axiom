"""A five-way classifier over frozen Nano activations, shared by fit and inference."""

ROUTES = ("inherit","reading","program","transform","writing")


def head():
    import mlx.nn as nn
    from model.nano.model import WIDTH
    return nn.Sequential(nn.Linear(2*WIDTH,64), nn.GELU(), nn.Linear(64,len(ROUTES)))


def features(mx, language, batch):
    """Right padding is invisible to the causal model at all pooled positions."""
    width = max(map(len,batch))
    sizes = mx.array([len(row) for row in batch])
    ids = mx.array([row+[0]*(width-len(row)) for row in batch])
    hidden,_ = language.hidden(ids)
    hidden = hidden.astype(mx.float32)
    keep = mx.arange(width)[None,:] < sizes[:,None]
    avg = mx.sum(mx.where(keep[:,:,None],hidden,0),axis=1)/sizes[:,None]
    end = hidden[mx.arange(len(batch)),sizes-1]
    def scale(x):
        return x*mx.rsqrt(1e-6+mx.mean(x*x,axis=1,keepdims=True))
    return mx.stop_gradient(mx.concatenate([scale(avg),scale(end)],axis=1))


def accepts(scores, route):
    # A complete parse is mandatory. Let the classifier veto weak or implausible routes.
    score = scores[ROUTES.index(route)]
    return score >= 0.05 and sum(v>score for v in scores)<=1 and scores[0]<0.90


def eligible(language, net, ids, route):
    import mlx.core as mx
    scores = mx.softmax(net(features(mx,language,[ids])),axis=-1)[0].tolist()
    return accepts(scores,route)
