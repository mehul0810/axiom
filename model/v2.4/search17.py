"""Bounded local lexical shortlist, reranked using this decoder's learned token embeddings."""
from paths17 import *
import sqlite3,os,json,re
from reference import connection,INDEX
from checkpoint import digest
import mlx.core as mx
from tokenizer import Tokenizer
STORE=WORK/'titles.sqlite'
STOP=set('is are or from an the a in of what where why that to how can for explain give me could please you us do does tell about with describe find by define my which who when was were on at also show would like information this need know some something want more your i called known as'.split())

def terms(text):
    return list(dict.fromkeys(w for w in re.findall(r'[a-z0-9]+',text.casefold()) if w not in STOP and len(w)>1))[:12]

def build():
    src=connection()
    path=STORE.with_suffix('.building')
    if STORE.exists() or path.exists(): raise FileExistsError(path)
    db=sqlite3.connect(path)
    db.execute("CREATE VIRTUAL TABLE lookup USING fts5(topic,lead,url UNINDEXED,tokenize='porter unicode61')")
    db.executemany('INSERT INTO lookup VALUES(?,?,?)',src.execute('SELECT topic,lead,source FROM article ORDER BY topic'))
    db.commit()
    n=db.execute('SELECT count(*) FROM lookup').fetchone()[0]
    db.close()
    os.replace(path,STORE)
    (ROOT/'search17.json').write_text(json.dumps(dict(articles=n,source=digest(INDEX),sha256=digest(STORE)),indent=2))

class Search:
    def __init__(self,net):
        spec=json.loads((ROOT/'search17.json').read_text())
        if digest(STORE)!=spec['sha256']: raise ValueError('Local reference index checksum mismatch')
        self.db=sqlite3.connect(STORE.as_uri()+'?mode=ro',uri=True)
        self.tok=Tokenizer()
        self.net=net

    def features(self,strings):
        pieces=[self.tok.encode(' '+' '.join(terms(s)))[:64] for s in strings]
        ids=mx.array([p+[0]*(64-len(p)) for p in pieces])
        mask=mx.arange(64)[None,:]<mx.array([len(p) for p in pieces])[:,None]
        x=(self.net.embed(ids).astype(mx.float32)*mask[:,:,None]).sum(1)
        return x/mx.maximum(mx.linalg.norm(x,axis=1,keepdims=True),1e-6)

    def rank(self,text):
        query=terms(text)
        if not query or len(text)>256: return []
        search=' OR '.join('"'+s+'"' for s in query)
        candidates=self.db.execute('SELECT topic,lead,url FROM lookup WHERE lookup MATCH ? ORDER BY bm25(lookup,5.0,1.0) LIMIT 24',(search,)).fetchall()
        if not candidates: return []
        features=self.features([text]+[t+' '+lead for t,lead,_ in candidates])
        sims=(features[1:]@features[0]).tolist()
        scored=[]
        for i,(topic,lead,url) in enumerate(candidates):
            overlap=len(set(query)&set(terms(lead)))/len(query)
            score=.50*overlap+.35*sims[i]+.15/(1+i)
            scored.append((score,overlap,topic,lead,url))
        return sorted(scored,reverse=True)

    def answer(self,text,explicit=False):
        if not explicit and (not re.match(r"^(?:please |can you |could you )?(?:explain|what (?:is|are)|tell me about|describe|define|who (?:is|was))\b",text,re.I)
            or re.search(r"\b(?:i|my|me personally|mine|your|you are|now|current|today|price|health|treatment)\b",text,re.I)): return None
        candidates=self.rank(text)
        if not candidates: return None
        score,overlap,topic,lead,url=candidates[0]
        if not explicit and (overlap<1 or score<.66 or not set(terms(topic))<=set(terms(text))): return None
        if explicit and overlap<.45: return None
        return 'Simple English Wikipedia (2023) · '+lead,[url]

if __name__=='__main__': build()
