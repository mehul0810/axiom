"""Delegate exact operations and grounding, generate open dialogue from neural weights."""
from paths17 import *
import re
from copy import copy
from conversation import Conversation,COPY,NEGATIVE,ASK,PERSONAL,UNKNOWN,CLARIFY,key,triple
from evidence import ROOT as READER,PALETTE
from generate import failed
from search17 import Search
from task_routing import classify

SENSITIVE=re.compile(r'\b(?:passwords?|secrets?|passcode|api key|private key|access token|credentials?|pin code|email address|phone number)\b|@|\d{7}',re.I)

def personal_relation(text):
    request=re.sub(r'^\s*(?:please\s+)?(?:(?:can|could|would|will) you\s+(?:please\s+)?)?','',text,flags=re.I)
    direct=re.fullmatch(r"(?:what(?:'s| is| was)|which is|do you (?:remember|know)|tell me(?: about)?|remind me(?: of)?|remember|recall)\s+my\s+(name|location|home)(?:\s+please)?\s*[?.!]*",request,re.I)
    if direct: return direct.group(1).casefold()
    if re.fullmatch(r'who\s+am\s+i(?:\s+please)?\s*[?.!]*',request,re.I): return 'name'
    if re.fullmatch(r'what\s+(?:should|can|will|do)\s+you\s+(?:call|address)\s+me(?:\s+please)?\s*[?.!]*',request,re.I): return 'name'
    return None

class Personal(Conversation):
    def __init__(self,path,model,generate):
        super().__init__(path,READER,model)
        self.generate=generate
        self.creative=False
        self.history=[]
        self.task_history=[]
        self.task_kind=None
        self.search=None
        self.used=[]
    def retrieve(self,text,explicit=False):
        if self.search is None: self.search=Search(self.model())
        return self.sourced(self.search.answer(text,explicit))
    def respond(self,text):
        answer=super().respond(text)
        if SENSITIVE.search(text) or SENSITIVE.search(answer):
            self.dialog.reset()
            self.history.clear()
            self.clear_task()
        return answer

    def command(self,q):
        self.clear_task()
        if q.startswith('/search '):
            self.mem.pending=False
            self.mem.store.cancel()
            self.clear_trace()
            self.last_source=None
            return self.retrieve(q[8:],True) or UNKNOWN
        answer=super().command(q)
        if q.split()[0] in ('/forget','/undo','/reset','/confirm'):
            self.history.clear()
            self.used=[]
        if q=='/help': answer+='\n/search words searches local reference excerpts.'
        return answer

    def related(self,text):
        # Restrict context to directly named entities. Never include the entire database.
        if re.search(r'\b(?:without|exclude|omit|avoid|never|not|no|confidential|private)\b|\b\w+n[\x27’]t\b|\bleave\b.{0,80}\bout\b',text,re.I): return []
        # Restrict each fact to the object of an affirmative use instruction.
        requests=re.findall(r'\b(?:use|using|include|including|mention|insert|add)\s+my\s+([\w ]{1,80}?)(?=\s+(?:but|and|without|while|with|to|in|for)\b|[,.!?;]|$)',text,re.I)
        permissions=[set(re.findall(r'\w+',item.casefold())) for item in requests]
        if not permissions: return []
        selected=[]
        for fact in reversed(self.mem.view()):
            subject=fact['subject']
            relation=fact['relation']
            anchor=relation if subject.casefold()=='me' else subject
            allowed={'name','favorite','color','location','owner','carrier','friend','parent'}
            if relation.casefold() not in allowed: continue
            keys=set(re.findall(r'\w+',anchor.casefold()))
            if subject.casefold()!='me': keys.update(re.findall(r'\w+',relation.casefold()))
            if not keys or not any(keys<=permission for permission in permissions): continue
            if re.search(r'password|secret|address|phone|token|email|credential|passcode|private|key|@|\d{6}', ' '.join((subject,relation,fact['value'])),re.I): continue
            selected.append(f"{subject} | {relation} | {fact['value']}")
            if len(selected)>=3: break
        return selected

    def recall(self,text):
        # Free composition must not resolve custom database keys implicitly.
        if self.creative or SENSITIVE.search(text): return UNKNOWN
        if NEGATIVE.search(text):
            self.route='unknown'
            return None
        plain=re.sub(r'\b(tell|show|give)\s+me\b',r'\1',text,flags=re.I)
        plain=re.sub(r'^\s*(?:(?:can|could|would|will) you (?:please )?|please )','',plain,flags=re.I)
        # Generic questions must not implicitly read first-person personal facts.
        # Explicit personal or referential language can still use memory.
        request=re.sub(r'^\s*(?:please\s+)?(?:(?:can|could|would|will) you\s+(?:please\s+)?)?','',text,flags=re.I)
        relation=personal_relation(text)
        if relation:
            matches=[f for f in self.mem.view() if f['subject'].casefold()=='me' and f['relation'].casefold()==relation]
            self.route='memory'
            if len(matches)!=1: return UNKNOWN
            self.mem.focus=[('me',relation)]
            self.mem.source=matches[0].get('id','session')
            return matches[0]['value']
        preference=re.fullmatch(r'(?:what|which)\s+([\w-]{1,32})\s+do\s+i\s+(?:prefer|like|love)(?:\s+(?:best|most))?\s*[?.!]*',request,re.I)
        if preference:
            matches=[f for f in self.mem.view() if f['subject'].casefold()==preference.group(1).casefold() and f['relation'].casefold()=='favorite']
            self.route='memory'
            if len(matches)!=1: return UNKNOWN
            self.mem.focus=[key(matches[0])]; self.mem.source=matches[0].get('id','session')
            return matches[0]['value']
        explicit_personal=bool(re.fullmatch(r"(?:what(?:'s| is| was)|which is|do you remember|tell me|remember|recall)\s+my\s+favou?rite\s+[\w-]+(?:\s+please)?\s*[?.!]*|(?:who\s+am\s+i|where\s+(?:do|did)\s+i\s+live|what\s+(?:did|do)\s+you\s+call\s+me|(?:do you\s+)?(?:remember|recall)\s+me)(?:\s+please)?\s*[?.!]*",request,re.I))
        focused_reference=bool(self.mem.focus and re.match(r'^\s*(?:what|where|who|which)(?:\s+(?:color|colour|name))?\s+(?:is|was|are|were)\s+(?:it|they|them)\b',plain,re.I))
        if not explicit_personal and not focused_reference:
            # Resolve an explicitly named object against a scoped copy of the
            # evidence reader. Never include first-person or sensitive facts.
            facts=[]
            alias_match=re.search(r'\b(?:my|the|this|that)\s+([\w-]+)\s*(?:now|please)?\s*[?.!]*$',plain,re.I)
            alias=alias_match.group(1).casefold() if alias_match else None
            for fact in self.mem.view():
                subject=fact['subject'].strip()
                exact=re.search(r'\b(?:my|the|this|that)\s+'+re.escape(subject)+r'\b',plain,re.I)
                suffix=alias and key(fact) in self.mem.temporary and subject.casefold().endswith(' '+alias)
                if subject.casefold()=='me' or not (exact or suffix): continue
                if fact['relation'].casefold() not in {'name','color','location','owner','carrier','friend','parent'}: continue
                if re.search(r'password|secret|address|phone|token|email|credential|passcode|private|key|@|\d{6}', ' '.join((subject,fact['relation'],fact['value'])),re.I): continue
                facts.append(fact)
            if facts:
                where=re.fullmatch(r"(?:(?:(?:can|could|do|would)\s+you\s+)?(?:please\s+)?(?:know|remember|tell(?:\s+me)?)\s+)?where(?:['’]s|\s+(?:is|are|was|were)|\s+(?:do|did)\s+i\s+(?:put|leave|place|store|keep)|\s+i\s+(?:put|left|placed|stored|kept))\s+(?:my|the|this|that)\s+([\w -]+?)(?:\s+(?:now|please))?\s*[?.!]*",plain,re.I)
                named=where.group(1).strip().casefold() if where else None
                locations=[f for f in facts if f['relation'].casefold()=='location' and (f['subject'].casefold()==named or key(f) in self.mem.temporary and f['subject'].casefold().endswith(' '+str(named)))]
                subjects={f['subject'].casefold() for f in locations}
                if where and len(subjects)==1 and len(locations)==1:
                    fact=locations[0]; self.route='memory'; self.mem.focus=[key(fact)]
                    self.mem.source=fact.get('id','session')
                    self.trace=[f"{fact['subject']} | {fact['relation']} | {fact['value']} (session)" if key(fact) in self.mem.temporary else f"{fact['subject']} | {fact['relation']} | {fact['value']} (confirmed)"]
                    return fact['value']
                reader=copy(self.reader)
                reader.reset()
                answer=reader.answer(text,facts)
                matches=[f for f in facts if answer and answer.casefold()==f['value'].casefold()]
                if len(matches)==1:
                    self.trace=reader.trace
                    self.route='memory'
                    self.mem.source=matches[0].get('id','session')
                    return answer
            self.route='unknown'
            return None
        return super().recall(text)

    def deny(self,text):
        # Normalize common contractions before the existing evidence-based denial.
        # A past denial alone does not establish that a current fact changed.
        if re.search(r"\b(?:was|were)(?:\s+(?:not|never|no longer)|n['’]t)\b",text,re.I): return None
        normalized=re.sub(r"\b(is|are)n['’]t\b",r'\1 not',text,flags=re.I)
        normalized=re.sub(r'\s+(?:anymore|any longer)(?=[.!]?\s*$)','',normalized,flags=re.I)
        # The inherited parser adds an affirmative edge while interpreting a
        # denial. Restore the original graph minus successfully denied facts.
        before=list(self.reader.edges)
        self.reader.edges=[]
        try:
            return super().deny(normalized)
        finally:
            self.reader.edges=[e for e in before if key(triple(e.s,'home' if e.residence else e.r,e.v)) not in self.mem.denied]

    def clear_task(self):
        self.task_history.clear()
        self.task_kind=None

    def generate_task(self,text,kind):
        if kind!='follow-up' and not (kind=='request' and self.task_kind=='premise'):
            self.clear_task()
        self.history.clear()
        self.mem.focus=[]
        answer=self.generate(text,self.task_history,[])
        accepted=not failed(answer,text)
        # Retain the user’s constraint even when the decoder gives no usable reply.
        # Memory facts, source results and unrelated dialogue never enter this buffer.
        self.task_history=(self.task_history+[(text,answer if accepted else '')])[-6:]
        self.task_kind=kind
        self.route='decoder task' if accepted else 'abstain task'
        return answer if accepted else UNKNOWN

    def route_turn(self,text):
        topic=re.match(r'^(?:new topic|different (?:question|topic)|switch(?:ing)? topics?|(?:now )?change topics?|anyway)\s*[:,.!]\s*(.+)$',text,re.I)
        if topic:
            text=topic.group(1)
            self.history.clear()
            self.clear_task()
            self.mem.focus=[]
            self.passage=None
            self.last_source=None
            self.dialog.reset()
        creative=bool(re.match(r'^(?:(?:please |(?:can|could|would|will) you (?:please )?)?)(?:write|draft|compose|create|suggest|brainstorm|tell (?:me )?a|generate|imagine|show me (?:an? )?(?:example|function))\b',text,re.I))
        code_request=bool(re.search(r'\b(?:python|javascript|typescript|swift|rust|java|sql|bash)\b',text,re.I) and re.search(r'\b(?:write|create|implement|code|program|function|class|debug|fix|explain|show)\b|\bhow (?:do|can) (?:i|we)\b',text,re.I))
        creative=creative or code_request
        revision=re.sub(r'^(?:actually|no|sorry)[,.:!]+\s*','',text,flags=re.I)
        continuation=bool(re.match(r'^(?:please |(?:can|could|would|will) you (?:please )?)?(?:make|rewrite|change|improve|fix|continue|shorten|explain)\s+(?:it|that|this|the (?:code|function|answer|example))\b',revision,re.I))
        continuation=continuation or bool(re.search(r'\b(?:that|this|the previous|the earlier) (?:function|code|script|answer|example|story|poem)\b',revision,re.I))
        if continuation:
            creative=True
        self.creative=creative
        self.used=[]
        if SENSITIVE.search(text):
            self.history.clear()
            self.clear_task()
            self.route='private'
            return 'Use /recall subject | relation for an explicit local lookup.'
        if re.fullmatch(r'(?:reply|respond|answer|return|write|say|print) (?:with )?(?:just |only )?(?:the )?(?:word|text|string)[: ]+(.+)',text,re.I):
            self.history.clear()
            self.clear_task()
            return super().route_turn(text)
        if personal_relation(text) and not NEGATIVE.search(text):
            self.history.clear()
            self.clear_task()
            return self.recall(text)
        # A focused fact correction is separate from revising a generated draft.
        correction=re.fullmatch(r'(?:no[, ]+|actually[, ]+)?(?:change (?:that|it) to [\w -]{1,40}?|make that [\w -]{1,40}? instead)[.!]*',text,re.I)
        color_change=re.fullmatch(r'(?:no[, ]+|actually[, ]+)?make that ([\w-]+)[.!]*',text,re.I)
        if color_change and len(self.mem.focus)==1 and self.mem.focus[0] in (('color','favorite'),('colour','favorite')) and color_change.group(1).casefold() in PALETTE:
            correction=color_change
        if correction and not self.history and len(self.mem.focus)==1 and self.mem.focus[0][1] in ('name','favorite') and not NEGATIVE.search(text):
            self.creative=False
            self.clear_task()
            return super().route_turn(text)
        active_task=self.task_kind in ('premise','request','follow-up')
        task='follow-up' if active_task and continuation else classify(text,active_task=active_task)
        if task and COPY.search(text):
            self.clear_task()
            self.history.clear()
            self.creative=False
            return super().route_turn(text)
        if task:
            return self.generate_task(text,task)
        self.clear_task()
        # Composition is read-only. Do not let legacy fact-write heuristics
        # interpret revision instructions as updates to personal memory.
        if creative:
            self.mem.focus=[]
            if not continuation:
                self.history.clear()
            self.used=self.related(text)
            answer=self.generate(text,self.history,self.used)
            if failed(answer,text):
                self.route='abstain'
                return UNKNOWN
            self.route='decoder'
            if not self.used and not SENSITIVE.search(answer):
                self.history=(self.history+[(text,answer)])[-6:]
            return answer
        result=super().route_turn(text)
        social=self.dialog.last_intent
        protected=self.route in ('memory','relations','neural span','copy','calculator','sources')
        if protected and result!=UNKNOWN:
            self.history.clear()
            return result
        # Unverified generation never silently replaces an uncertain personal fact.
        if self.route=='write check' and result in ('Got it.',CLARIFY):
            self.history.clear()
            return result
        if (social in ('previous','reject','clarify','change','identity','help') or NEGATIVE.search(text)) and not creative:
            if social in ('reject','change'): self.history.clear()
            return result
        # A conversational 'tell me' is not by itself a request for stored personal facts.
        public_text=re.sub(r'\b(tell|show|give)\s+me\b',r'\1',text,flags=re.I)
        if result==UNKNOWN and not creative and not PERSONAL.search(public_text) and self.route in ('unknown','memory'):
            found=self.retrieve(text)
            if found:
                self.history.clear()
                return found
        if result in (UNKNOWN,CLARIFY) and not creative:
            self.history.clear()
            return result
        if social=='delegate' and not creative and self.route!='write check': return result
        if self.route=='write check' and result and 'rephrase' not in result: return result
        self.used=self.related(text)
        answer=self.generate(text,self.history,self.used)
        if failed(answer,text):
            self.route='abstain'
            return UNKNOWN
        self.route='decoder'
        if not self.used and not SENSITIVE.search(answer):
            self.history=(self.history+[(text,answer)])[-6:]
        return answer
