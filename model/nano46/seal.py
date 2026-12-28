from .fit import PIN,ROOT,digest,train,identity,examples,encode

if __name__=="__main__":
    sha = digest(ROOT/"blind.json")
    if PIN.exists() or sha!="f87804ca0f3d7421eaee1a52d87473b16ac279811dea3ebc082a7475178f5fb1":
        raise ValueError("Verify the independent panel")
    pairs = examples()
    _,order = encode(pairs)
    train.save(PIN,dict(identity=identity(pairs,order),blind=sha))
