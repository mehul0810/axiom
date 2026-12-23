from paths17 import *
import argparse,json,os
from engine import limits,mx
from governor import Governor
from unified import decoder
from generate import Generate,clean
from assistant17 import Personal
from checkpoint import digest

def run():
    p=argparse.ArgumentParser(description='Axiom 2.4 research CLI')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--device',choices=['cpu','gpu','auto'],default='auto')
    p.add_argument('--memory',type=Path)
    p.add_argument('--explain',action='store_true')
    p.add_argument('--tokens',type=int,default=72)
    p.add_argument('--temperature',type=float,default=.45)
    p.add_argument('--seed',type=int,default=171)
    sub=p.add_subparsers(dest='cmd',required=True)
    for name in ('info','status','chat'): sub.add_parser(name)
    for name in ('ask','raw','complete'): sub.add_parser(name).add_argument('text')
    read=sub.add_parser('read')
    read.add_argument('passage')
    read.add_argument('text')
    a=p.parse_args()
    if not (1<=a.tokens<=256 and 0<=a.temperature<=2): p.error('Use 1–256 tokens and temperature 0–2.')
    if a.memory and a.cmd not in ('chat','ask'): p.error('Saved memory is only for ask or chat.')
    gate=Governor()
    if a.cmd=='status':
        candidates=sorted(p.name for p in ROOT.glob('candidate-*') if (p/'meta.json').exists())
        print(json.dumps(dict(machine=gate.status(),completed_candidates=candidates,
                              final_ready=(ROOT/'foundation/ground.json').exists()),indent=2))
        return
    base=Path(os.getenv('AXIOM_CALLER_DIR',os.getcwd()))
    folder=base/a.checkpoint if a.checkpoint else ROOT/'foundation'
    if not (folder/'meta.json').exists(): p.error('Checkpoint not available. Run ./axiom status to see training progress.')
    meta=json.loads((folder/'meta.json').read_text())
    if a.cmd=='info':
        print(json.dumps(dict(version='2.4',grounded=(folder/'ground.json').exists(),checkpoint=meta),indent=2))
        return
    def schedule():
        device=a.device
        if device=='auto':
            state=gate.status()
            device='gpu' if state.get('metal_available') and not state.get('paused',True) else 'cpu'
        mx.set_default_device(getattr(mx,device))
        return device
    device=schedule()
    limits()
    interactive=a.cmd in ('chat','ask','read')
    if interactive and not (folder/'ground.json').exists():
        p.error('This checkpoint is for raw and complete only until the memory heads finish training.')
    net=decoder(folder,attach=interactive)
    generate=Generate(net,a.tokens,a.temperature,a.seed)
    if not interactive:
        print(generate(a.text,complete=a.cmd=='complete') or '[No generated text]')
        return
    bot=Personal(base/a.memory if a.memory else ':memory:',lambda:net,generate)
    def reply(text):
        device=schedule()
        if a.cmd=='chat' and text.startswith('/'):
            if text.startswith('/raw '):
                bot.command('/cancel')
                bot.clear_trace()
                return generate(text[5:]) or '[No generated text]'
            return clean(bot.command(text))
        answer=bot.read(a.passage,text) if a.cmd=='read' else bot.respond(text)
        if a.explain:
            print(json.dumps(dict(route=bot.route,device=device,evidence=bot.trace,
                                  memory_slots=len(bot.used))),file=sys.stderr)
        return clean(answer)
    try:
        if a.cmd!='chat':
            print(reply(a.text))
            return
        print(f"Axiom 2.4 experimental • {device} • {meta['step']:,} checkpoint updates • 2048 tokens")
        print('Confirmed memories persist locally in an unencrypted database.' if a.memory else 'Session only. No chat log is saved by Axiom.')
        print('Generated replies can be wrong. /help for commands • /why for sources • /quit exits')
        while True:
            try: text=input('you > ').strip()
            except EOFError: break
            if text=='/quit': break
            if not text: continue
            try: print(('' if text.startswith('/') else 'axiom > ')+reply(text),flush=True)
            except ValueError as error: print('Axiom:',error)
    finally: bot.mem.close()

if __name__=='__main__':
    try: run()
    except KeyboardInterrupt: sys.exit(130)
    except (ValueError,OSError,RuntimeError,KeyError) as error: sys.exit(f'Axiom: {error}')
