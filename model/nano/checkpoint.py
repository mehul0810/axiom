"""Atomic checkpoints with explicit provenance and ordered fallback to the previous save."""
from pathlib import Path
from mlx.utils import tree_flatten,tree_map_with_path
import mlx.core as mx
import hashlib,json,os,tempfile

def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def atomic_json(p,d):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2))
    os.replace(tmp,p)

def save(folder,e,meta):
    step=e.opt.step.item()
    stem=f'step-{step:08d}'
    weights=folder/(stem+'.safetensors')
    tmp=folder/'writing.safetensors'
    arrays=dict(tree_flatten(dict(net=e.net.parameters(),opt=e.opt.state)))
    mx.save_safetensors(str(tmp),arrays)
    os.replace(tmp,weights)
    atomic_json(folder/(stem+'.json'),dict(meta,step=step,sha256=digest(weights)))
    # Keep the previous successful save, even after rolling back from a corrupt newer one.
    previous=getattr(e,'last_good',None)
    e.last_good=step
    if previous is not None and previous != step:
        for p in folder.glob('step-????????.json'):
            if not p.stem[5:].isdigit(): continue
            saved=int(p.stem[5:])
            if saved<previous and saved!=step:
                p.with_suffix('.safetensors').unlink(missing_ok=True)
                p.unlink()

def restore(folder,e,spec):
    template=dict(net=e.net.parameters(),opt=e.opt.state)
    expected=dict(tree_flatten(template))
    for p in sorted(folder.glob('step-????????.json'),reverse=True):
        weights=p.with_suffix('.safetensors')
        try:
            meta=json.loads(p.read_text())
            if not isinstance(meta,dict) or not isinstance(meta.get('spec'),dict): continue
            if not isinstance(meta.get('step'),int) or p.stem!=f"step-{meta['step']:08d}": continue
            if not isinstance(meta.get('validation'),list) or not meta['validation']: continue
            if any(not isinstance(meta.get(k),(int,float)) for k in ('params','elapsed','pauses')): continue
            if digest(weights)!=meta['sha256']: continue
        except (OSError,KeyError,ValueError): continue
        if spec!=meta['spec']: raise ValueError('Checkpoint settings, data or model differ')
        try:
            arrays=mx.load(str(weights))
            if arrays.keys()!=expected.keys(): continue
            if any(arrays[k].shape!=a.shape or arrays[k].dtype!=a.dtype for k,a in expected.items()): continue
            if arrays['opt.step'].item()!=meta['step']: continue
        except (OSError,ValueError,RuntimeError,KeyError): continue
        # Keep parameterless modules and the compiled optimizer dictionary intact.
        state=tree_map_with_path(lambda k,v:arrays[k],template)
        e.net.update(state['net'])
        e.opt.state.update(state['opt'])
        e.last_good=meta['step']
        return meta
    raise ValueError('No intact checkpoint matching expected state')

def publish(folder,e,meta):
    folder.parent.mkdir(parents=True,exist_ok=True)
    if folder.exists(): raise FileExistsError(folder)
    with tempfile.TemporaryDirectory(dir=folder.parent) as stage:
        root=Path(stage)
        file=root/'model.safetensors'
        e.net.save_weights(str(file))
        atomic_json(root/'meta.json',dict(meta,sha256=digest(file),step=e.opt.step.item()))
        if folder.exists(): raise FileExistsError(folder)
        os.rename(root,folder)
