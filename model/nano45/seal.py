from .fit import SEAL,ROOT,digest,train,identity,lessons

if __name__=="__main__":
    blind = digest(ROOT/"blind.json")
    if SEAL.exists() or blind!="8adbc14a50ffb97ef197da304ecf6818612158815d8f60a69d7f0020e10132f7":
        raise ValueError("Independent panel changed")
    train.save(SEAL,dict(identity=identity(lessons()),blind=blind))
