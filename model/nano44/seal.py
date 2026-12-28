from .train import PIN,ROOT,p,digest,train,identity,dataset

if __name__=="__main__":
    prev = p.BASE/"experiment43"
    pins = {"prior":digest(prev/"blind.json"),"blind":digest(ROOT/"blind.json"),
            "43":digest(prev/"binding.safetensors")}
    if PIN.exists() or pins!={
        "blind":"6b47d4980c43402a9dc9b5ea44c1839c448b4199ddd7df21e7cf568594f5e8e3",
        "prior":"e9bee444c212e3a0a90a90df1d8cd7a4f03eeb0d81a7375d13fdd38f1465d2bc",
        "43":"2fb8e92953f847786de861dfc35305fd07351fbce8e8e0a97a8d4cde47e71139"}:
        raise ValueError("Check independent panel and previous study")
    train.save(PIN,dict(identity=identity(dataset()),**pins))
