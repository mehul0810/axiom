"""Hand-authored transfer check. No model selection."""
from evals.nano42 import Candidate,prior,replay,read,digest,train,Path,correct

CASES = [
    ("Give the Python keyword call for beep(seconds: int) to sound for 6 seconds.","beep",dict(seconds=6)),
    ("Invoke zoom_in(percent: int) at 125 percent with keyword arguments.","zoom_in",dict(percent=125)),
    ("I need 3 copies of page 42. Only the Python keyword call please. print_page(page: int, copies: int)",
     "print_page",dict(page=42,copies=3)),
    ("Book 7 nights for 2 people. Use stay(guests: int, nights: int) and return a Python call with keywords.",
     "stay",dict(guests=2,nights=7)),
    ("Use a Python call with keyword arguments to schedule an alarm at 8:15. clock.set_alarm(hour: int, minute: int)",
     "clock.set_alarm",dict(hour=8,minute=15)),
    ("We need a grid of 16 columns across 9 rows. Write only a Python keyword call to grid(rows: int, columns: int).",
     "grid",dict(rows=9,columns=16)),
    ("Call dispatch(vans: int, crates: int) in Python with keywords. Transport 17 crates in 4 vans.",
     "dispatch",dict(vans=4,crates=17)),
    ("At 12 frames per second make a clip lasting 5 seconds. Python keyword call only. clip(seconds: int, fps: int)",
     "clip",dict(seconds=5,fps=12)),
    ("The server should wait 30 seconds between each of 3 attempts. Invoke retry(attempts: int, delay: int) with keyword arguments.",
     "retry",dict(attempts=3,delay=30)),
    ("Translate left by 7 and up by 2 on the Cartesian plane. Python keyword call for shift(dx: int, dy: int).",
     "shift",dict(dx=-7,dy=2)),
    ("Where is the origin? Supply a Python keyword call for mark(x: int, y: int).","mark",dict(x=0,y=0)),
    ("Make the RGB color pure red at full 8-bit intensity. Python call with keyword arguments to rgb(red: int, green: int, blue: int).",
     "rgb",dict(red=255,green=0,blue=0))
]


def run():
    path = Path(__file__).with_suffix(".json")
    rows = [dict(prompt=q) for q,_,_ in CASES]
    pins,flags = [],[]
    for model in (prior.Pilot(),Candidate()):
        replies,sha = model.collect("nano42_manual",rows,96)
        pins.append(sha)
        flags.append([correct(r["answer"],name,v) for r,(_,name,v) in zip(replies,CASES,strict=True)])
    result = dict(source=digest(Path(__file__)),answers=pins,changes=replay.compare(*flags))
    if not path.exists():
        train.save(path,result)
    if read(path)!=result:
        raise ValueError("Probe changed")
    print(result)


if __name__=="__main__":
    run()
