"""Create counterfactual task dialogues plus independently authored examples and prior replay."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from tokenizer import ASSISTANT, BOS, EOS, USER, Tokenizer

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1] / 'work'
MAX_TOKENS = 257
TOK = Tokenizer()

# An option has a plan, its resource requirements, and a concrete first step.
# Templates create training records only. The runtime does not import this module.
ACTIVITIES = [
    ('drawing', 'trace a leaf outline', 'draw a three-view still life', 'place a leaf on the page', 'set three objects beside a lamp'),
    ('writing', 'write one scene opening', 'draft a three-scene outline', 'give the character a clear goal', 'write a one-line goal for each scene'),
    ('tidying', 'clear one corner of the desk', 'sort the entire desk', 'move loose paper into one stack', 'group items by where they belong'),
    ('photo practice', 'frame one object by a window', 'photograph objects in three light setups', 'turn the object toward the window', 'mark a spot for each light setup'),
    ('rehearsal', 'practice the first paragraph aloud', 'rehearse the whole talk twice', 'open with the main point', 'time the first full run'),
    ('language practice', 'read five sentences aloud', 'record and review a short conversation', 'pick a paragraph you already understand', 'prepare three questions for the recording'),
    ('crafts', 'fold a paper bookmark', 'make a small paper display', 'fold one corner into a triangle', 'sketch the layout on scrap paper'),
    ('music practice', 'play one phrase slowly', 'practice the whole piece in sections', 'identify the two hardest notes', 'mark where each section begins'),
    ('garden planning', 'list three seeds for one pot', 'draw a plan for all your pots', 'check how much sun the pot gets', 'sketch the space each pot occupies'),
    ('packing', 'lay out the essentials', 'pack and check every bag', 'put your list beside the bag', 'group the items by bag'),
    ('gift preparation', 'make a handwritten tag', 'assemble and decorate a small gift box', 'write the recipient’s name on scrap paper', 'place all the pieces on the table'),
    ('reading', 'read and summarize one page', 'take notes on a full chapter', 'put a pencil beside the book', 'mark the chapter headings first'),
    ('puzzle practice', 'solve one clue', 'complete a small puzzle grid', 'start with the shortest clue', 'mark the clues you can answer immediately'),
    ('board game prep', 'sort one tray of pieces', 'set up a full practice round', 'place the tokens beside the tray', 'lay out the board and the score sheet'),
    ('fabric practice', 'draw a line on a scrap', 'mark a full practice layout', 'flatten the scrap on a table', 'trace the outline on paper first'),
    ('room sketching', 'sketch one wall', 'make a scaled plan of the room', 'mark the door on the page', 'measure the longest side first'),
]
SESSIONS = [
    ('I want to make time for {topic}. I can {short} in {small} minutes or {long} in {large} minutes.',
     'I only have {cap} minutes today. Which one should I choose?'),
    ('I am planning some {topic}. My options are to {long}, which takes {large} minutes, or to {short}, which takes {small}.',
     'Which option is the most substantial one that fits in {cap} minutes?'),
    ('Could you help me choose a {topic} activity? To {short} takes {small} minutes. To {long} takes {large}.',
     'I have {cap} minutes before I have to leave. Pick the bigger option that will fit.'),
    ('For {topic}, I wrote down two ideas: {long} ({large} min) and {short} ({small} min).',
     'Suggest one that fits the {cap} minutes I have. Pick the longer one if both fit.'),
]
REPLIES = [
    'Try to {option}. It takes {duration} minutes. Start by doing this: {first}.',
    'You can {option} in {duration} minutes. First, {first}.',
    'Choose the {duration}-minute option: {option}. Start by taking this step: {first}.',
    'I’d {option}. Budget {duration} minutes, and start by doing this: {first}.',
]

def dig(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def encode(turns):
    tokens = [BOS]
    for user, answer in turns:
        tokens.extend([USER, *TOK.encode(user), ASSISTANT])
        start = len(tokens)
        tokens.extend(TOK.encode(' '+answer))
    tokens.append(EOS)
    if len(tokens)>MAX_TOKENS or len(tokens)-start<3:
        raise ValueError('Training record exceeds the adapter window')
    return tokens,start

def record(group, source, turns, alternate=None, all_turns=False):
    ids,start = encode(turns)
    row = dict(group=group,source=source,ids=ids,start=start,all_turns=all_turns)
    if alternate:
        other,other_start = encode(turns[:-1]+[(turns[-1][0],alternate)])
        assert other_start==start and other[:start]==ids[:start]
        row.update(alternate=other,alternate_start=other_start)
    return row

def pairs():
    rng=random.Random(2407)
    used_time=set()
    for index,(topic,short,long,first,last) in enumerate(ACTIVITIES):
        for style,(intro,follow) in enumerate(SESSIONS):
            for shift in range(3):
                while True:
                    small=rng.randint(3,23)
                    cap=small+rng.randint(4,19)
                    durations=(cap+rng.randint(1,12),rng.randint(small+1,cap))
                    keys={(small,large,cap) for large in durations}
                    if not keys & used_time:
                        used_time.update(keys)
                        break
                group=f'options-{index}-{style}-{shift}'
                form=REPLIES[(index+style+shift)%len(REPLIES)]
                for choice in range(2):
                    large=durations[choice]
                    values=dict(topic=topic,short=short,long=long,small=small,large=large)
                    opening=intro.format(**values)+ " I prefer the more involved option when time allows."
                    answers=[form.format(option=short,duration=small,first=first),form.format(option=long,duration=large,first=last)]
                    if shift==0:
                        premise=opening+f' I have {cap} minutes today.'
                        turns=[(premise,'You want to fit the activity into the time you have.'),
                               ('Which should I pick, and how should I start?',answers[choice])]
                    else:
                        turns=[(opening,'How much time do you have available?'),(follow.format(cap=cap),answers[choice])]
                    yield ('dev' if index>=12 else 'train'),dict(record(group,'paired',turns,answers[1-choice]),
                          available_minutes=cap,short_minutes=small,long_minutes=large,selected=choice)

def main():
    curated_path=ROOT/'curated24.jsonl'
    replay=WORK/'lang22'
    pins=json.loads((replay/'data22.json').read_text())
    for split in ('train','dev'):
        if dig(replay/(split+'.jsonl'))!=pins[split]['sha256']:
            raise ValueError('Replay source has changed')
    curated=[json.loads(line) for line in curated_path.read_text().splitlines()]
    if len(curated)<35 or len({r['group'] for r in curated})!=len(curated):
        raise ValueError('Expected at least 35 distinct curated groups')
    for row in curated:
        for pair in row['turns']:
            if re.search(r'crypt|\b(?:rsa|aes|sha\d*|cipher|discrete.log|elliptic.curve|vulnerabilit\w*|exploit\w*|malware|password|phishing|pathogen|weapon\w*)\b|https?://|@',' '.join(pair),re.I):
                raise ValueError('Curated data must contain benign ordinary requests')
    random.Random(2401).shuffle(curated)
    sets={'train':[], 'dev':[]}
    for i,row in enumerate(curated):
        split='dev' if i<8 else 'train'
        sets[split].append(record(row['group'],'curated',row['turns'],all_turns=split=='train'))
    for split,row in pairs():
        sets[split].append(row)
    for split in sets:
        pool=[json.loads(line) for line in (replay/(split+'.jsonl')).open()]
        rng=random.Random(2402)
        rng.shuffle(pool)
        eligible=[r for r in pool if r['source'] in ('code','human') and len(r['ids'])<=MAX_TOKENS]
        for source in ('code','human'):
            selected=[r for r in eligible if r['source']==source]
            maximum=900 if split=='train' else 40
            sets[split].extend(selected[:maximum])
        rng.shuffle(sets[split])
    assert not {r['group'] for r in sets['train']} & {r['group'] for r in sets['dev']}
    dest=WORK/'lang24'
    manifest={'script':dig(Path(__file__)), 'curated_input':dig(curated_path),
              'replay_inputs':{name:pins[name]['sha256'] for name in sets}, 'training_tokens_cap':MAX_TOKENS-1}
    for split,rows in sets.items():
        path=dest/(split+'.jsonl')
        with path.open('x') as stream:
            for row in rows:
                stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
        manifest[split]={'sha256':dig(path),'counts':dict(Counter(r['source'] for r in rows))}
    (dest/'data24.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':
    main()
