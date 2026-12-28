"""Preflight for update isolation, teacher identity and gradient conflict."""
from evals.nano41 import Pilot
from evals.nano40 import worker


def main():
    with worker.model_session("training",planner=worker.Planner("eco")):
        from .network import mx, attach, protect, trainer, dot
        mx.set_default_device(mx.gpu)
        net = Pilot().load()
        x = mx.array([[256,258,12,33,259,42,257]*10])
        baseline = net.base(x)[0]
        mx.eval(baseline)
        model = attach(net)
        if not mx.array_equal(baseline,net.base(x)[0]).item():
            raise ValueError("Initial outputs changed")
        g = {"v":mx.array([1.,0.])}
        corrected,cross = protect({"v":mx.array([-1.,2.])},g)
        if cross.item()>=0 or dot(corrected,g).item()<0:
            raise ValueError("Projection failed")
        step,opt = trainer(model)
        ref = model.probabilities(x[:,:-1],x[:,1:])
        mx.eval(ref)
        mask = mx.ones_like(ref)>0
        print("trainable",model.count(),flush=True)
        for _ in range(2):
            loss,cross,norm = step(x,mask,x,mask,ref,mx.array(.0001))
            mx.eval(model.parameters(),opt.state)
            print(loss.item(),cross.item(),norm.item())
        if mx.array_equal(baseline,net.base(x)[0]).item():
            raise ValueError("Adapter disconnected")


if __name__=="__main__":
    main()
