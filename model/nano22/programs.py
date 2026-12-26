"""Paired Python lessons with behavioral oracles independent of the emitted source.

Each family supplies a contract, a body producing an ordered list named out,
a separate reference calculation, and ten inputs. No generated code runs here.
The caller must run verify_code.check before admitting either split.
"""
from collections import Counter
from itertools import groupby, product
from operator import add, mul, sub
from random import Random
import re
from textwrap import indent

from model.nano.tokenizer import Tokenizer
from model.nano11.sources import normal


def _numbers(n):
    return [[], [0], [-n], [n], [n-1, n, n+1], [n, n, -1, -1, n],
            [1, 0, -2, 2, 5, -5], [-3, -7, -2], list(range(-2*n, 2*n+2)),
            [n+1, -2*n, 1, 0, n, n, 2*n, -n-1]]


def _strings(n):
    s = 'X'*n
    return [[], [''], [' ', '\t'], [' A ', 'B', '  A '], [s, s+'y', s[:-1]],
            ['  '+s+' ', s, s.lower(), 'Faß', 'ΟΣ'], [s, '', '', s+' '],
            ['ß'*n, 'İ'*n, 'ΣοΣ', 'ÅÄ'], ['x y', 'two  words', '\ta\nb '],
            [v*n for v in ('z','a','t','ß','x','a','A')]]


def _tags(n, op, right):
    mode = ('lower','upper','casefold')[op]
    sign = '<=' if right else '>='
    desc = (f'Strip surrounding whitespace from each string in the list. Skip empty results. '
            f'Keep strings with length {sign} {n} before case conversion. '
            f'Apply str.{mode} to each survivor. Keep duplicates.')
    body = f'''out = []
for item in data:
    text = item.strip()
    if text and len(text) {sign} {n}:
        out.append(text.{mode}())'''

    def oracle(items):
        convert = (str.lower, str.upper, str.casefold)[op]
        sizes = range(1,n+1) if right else range(n,1+max(map(len,items),default=0))
        return [convert(s) for s in map(str.strip,items) if len(s) in sizes]

    return desc,body,oracle,_strings(n)


def _ledger(n, op, right):
    name = ('sum','minimum','maximum')[op]
    expr = ('totals.get(key, 0) + score','min(totals.get(key, score), score)',
            'max(totals.get(key, score), score)')[op]
    sign = '<=' if right else '>='
    desc = (f'Each entry in the list is [name, integer]. Compute the {name} per name. '
            f'In order of first appearance, emit [name, result] when the result is {sign} {n}.')
    body = f'''totals = {{}}
for key, score in data:
    totals[key] = {expr}
out = [[key, value] for key, value in totals.items() if value {sign} {n}]'''

    def oracle(items):
        result = []
        for key in dict(items):
            value = (sum,min,max)[op](v for k,v in items if k==key)
            if (value<n if right else value>n) or value==n:
                result.append([key,value])
        return result

    inputs = [[[('z','A','z','猫','b','A','x')[i%7],v] for i,v in enumerate(row)]
              for row in _numbers(n)]
    return desc,body,oracle,inputs


def _rolling(n, op, right):
    width = n+1
    name = ('sum','min','max')[op]
    stride = width if right else 1
    desc = (f'Read a list of integers in windows of {width}, starting at the first item. '
            f'Advance {stride} position(s) each time. Emit the {name} of each complete '
            'window and ignore incomplete windows.')
    body = f'''out = []
for i in range(0, len(data) - {width-1}, {stride}):
    out.append({name}(data[i:i + {width}]))'''

    def oracle(items):
        chunks = zip(*(items[i:] for i in range(width)))
        return [(sum,min,max)[op](group) for j,group in enumerate(chunks) if j%stride==0]

    inputs = _numbers(width)[:5]+[[4]*width,list(range(width)),list(range(width+1)),
                                  list(range(-width,2*width)),[-1,0,3]*width]
    return desc,body,oracle,inputs


def _patch(n, op, right):
    symbol = ('+','-','*')[op]
    missing = 'treat missing scores as zero' if right else 'leave records with no score unchanged'
    guard = '' if right else 'if "score" in row:\n        '
    desc = (f'The input is a list of dictionaries. Scores are integers when present. Set each score to score {symbol} {n}. '
            f'Preserve all other fields and {missing}. Return new dictionaries without modifying the originals.')
    body = f'''out = []
for row in data:
    new = row.copy()
    {guard}new["score"] = row.get("score", 0) {symbol} {n}
    out.append(new)'''

    def oracle(items):
        return [dict(row,score=(add,sub,mul)[op](row.get('score',0),n))
                if right or 'score' in row else dict(row) for row in items]

    inputs = [[],[{}],[{'name':'Z'}],[{'score':-n}],[{'score':0},{}],
              [{'score':1,'rank':2},{'rank':0}],[{'name':'A','score':n},{}],
              [{'name':'A','score':-1},{'name':'B','score':8}],
              [{'score':n}]*3,[{'score':5},{'x':n},{'score':-2},{}]]
    return desc,body,oracle,inputs


def _runs(n, op, right):
    sign = '<=' if right else '>='
    desc = (f'Group adjacent equal integers in a list into maximal runs. Keep runs of length '
            f'{sign} {n}. For each retained run emit '+('its repeated value.', 'its length.',
                                                         '[value, length].')[op])
    item = ('data[i]','j - i','[data[i], j - i]')[op]
    body = f'''out = []
i = 0
while i < len(data):
    j = i + 1
    while j < len(data) and data[j] == data[i]:
        j += 1
    if j - i {sign} {n}:
        out.append({item})
    i = j'''

    def oracle(items):
        result = []
        for value,group in groupby(items):
            length = len(list(group))
            if length==n or (length<n)==right:
                result.append((value,length,[value,length])[op])
        return result

    samples = _numbers(n)[:6]+[[9]*n,[-3]*(n+1),[1]*n+[0]+[1]*n,
                               [3]*(n+1)+[1]*(n-1)+[0]*n+[3]*(2*n)]
    return desc,body,oracle,samples


def _counts(n, op, right):
    sep = (',','|',';')[op]
    sign = '<=' if right else '>='
    desc = (f'Split the input string at every {sep!r}. Trim whitespace and discard empty fields. '
            f'Count case-sensitive matches. In first-seen order emit each distinct field '
            f'whose count is {sign} {n}.')
    body = f'''counts = {{}}
for part in data.split({sep!r}):
    key = part.strip()
    if key:
        counts[key] = counts.get(key, 0) + 1
out = [k for k in counts if counts[k] {sign} {n}]'''

    def oracle(text):
        tokens = filter(None,map(str.strip,re.split(re.escape(sep),text)))
        return [s for s,num in Counter(tokens).items() if num==n or (num<n)==right]

    inputs = ['',sep,sep*3,'A','A,B|C;D',sep.join(['b','A','a','A']),
              sep.join([' A ','A']*n),sep.join(['ß']*n+['Σ']*(n-1)),
              sep.join(['', 'b', '  ']*n),sep.join(['z','a','c','A']*n+['a'])]
    return desc,body,oracle,inputs


def _merge(n, op, right):
    # Two maps are supplied together, so order and absence are both observable.
    symbol = ('+','-','*')[op]
    base = 'right' if right else 'left'
    desc = (f'The argument holds [left, right], two dictionaries of string keys and integer values. '
            f'Visit the keys of {base} in insertion order. Emit [key, left value {symbol} right value] '
            f'for each, using {n} for any missing value.')
    body = f'''left, right = data
out = []
for key in {base}:
    value = left.get(key, {n}) {symbol} right.get(key, {n})
    out.append([key, value])'''

    def oracle(items):
        a,b = items
        return [[k,(add,sub,mul)[op](a[k] if k in a else n,b[k] if k in b else n)]
                for k in items[int(right)]]

    inputs = [[{},{}],[{'a':n},{}],[{},{'b':0}],[{'x':2},{'x':-1}],
              [{'A':2},{'a':2}],[{'y':0,'x':1},{'x':3,'b':4}],
              [{'':-1},{'z':-2}],[{'z':1,'a':9},{'a':9,'z':1}],
              [{'Å':3,'a':-2,'x':0},{'x':0}],
              [{'c':3,'a':-2,'A':0,'b':-2},{'A':1,'a':3,'d':0}]]
    return desc,body,oracle,inputs


def _running(n, op, right):
    from itertools import accumulate
    sign = '<=' if right else '>='
    what = ('zero-based index','running total','[index, total] with a zero-based index')[op]
    value = ('i','balance','[i, balance]')[op]
    desc = (f'Compute running sums of a list of integers, starting at zero. After each addition '
            f'whose new total is {sign} {n}, record the {what}.')
    body = f'''out = []
balance = 0
for i, number in enumerate(data):
    balance += number
    if balance {sign} {n}:
        out.append({value})'''

    def oracle(items):
        return [(i,v,[i,v])[op] for i,v in enumerate(accumulate(items)) if v==n or (v<n)==right]

    return desc,body,oracle,_numbers(n)


def _rows(n, op, right):
    name = ('sum','min','max')[op]
    sign = '<=' if right else '>='
    desc = (f'For every row in a ragged list of integer lists, keep just the numbers {sign} {n}. '
            f'Emit their {name} for that row. Omit rows left empty.')
    body = f'''out = []
for row in data:
    selected = [x for x in row if x {sign} {n}]
    if selected:
        out.append({name}(selected))'''

    def oracle(items):
        result = []
        for row in items:
            if row:
                allowed = range(min(row),n+1) if right else range(n,max(row)+1)
                filtered = list(filter(allowed.__contains__,row))
                if filtered:
                    result.append((sum,min,max)[op](filtered))
        return result

    rows = _numbers(n)
    samples = [[],[[]]]+[[rows[i],rows[i+1],[],rows[i+2]] for i in range(8)]
    return desc,body,oracle,samples


def _lines(n, op, right):
    marker = ('#','!','*')[op]
    which = 'last' if right else 'first'
    slice_ = f'-{n}:' if right else f':{n}'
    selected = "retained line if any" if n==1 else f"{n} retained lines, or all if fewer"
    desc = (f'Split the text with splitlines and trim whitespace from both ends of each line. '
            f'Retain nonempty lines not beginning with {marker!r}. Take the {which} {selected}, in input order.')
    body = f'''out = []
for line in data.splitlines():
    text = line.strip()
    if text and not text.startswith({marker!r}):
        out.append(text)
out = out[{slice_}]'''

    def oracle(text):
        valid = [s for s in map(str.strip,re.split(r'\r\n|\n|\r',text)) if s and s[0]!=marker]
        return [s for i,s in enumerate(valid) if (len(valid)-i<=n if right else i<n)]

    inputs = ['', ' ', '\n\n',' x ',' Å\r\n !A\n *B\r #C',marker+'x\ny'+marker,
              '\n'.join(['x']*n), '\n'.join(str(i) for i in range(n+1)),
              '\r'.join([' A ','b',marker,'C']*n), '\r\n'.join(['a','B','c','d']*n)]
    return desc,body,oracle,inputs


def _crop(n, op, right):
    side = 'last' if right else 'first'
    part = f'-{n}:' if right else f':{n}'
    case = ('lower','upper','swapcase')[op]
    selection = "character if present" if n==1 else f"{n} characters (all if shorter)"
    desc = (f'The input is a list of strings. For each string take its {side} {selection}, '
            f'then apply str.{case}. Keep whitespace and empty strings.')
    body = f'out = [text[{part}].{case}() for text in data]'

    def oracle(items):
        return [(str.lower,str.upper,str.swapcase)[op](''.join(
            ch for i,ch in enumerate(s) if (len(s)-i<=n if right else i<n))) for s in items]

    return desc,body,oracle,_strings(n)


def _bins(n, op, right):
    width = n+1
    expr = f'-(-v // {width})' if right else f'v // {width}'
    rounding = 'up toward positive infinity' if right else 'down toward negative infinity'
    what = ('count','sum','largest value')[op]
    action = ('len(group)','sum(group)','max(group)')[op]
    desc = (f'Group the integer list by the quotient of each value divided by {width}, rounded '
            f'{rounding}. For each occupied group in order of first appearance, '
            f'emit [quotient, {what} of original values].')
    body = f'''groups = {{}}
for v in data:
    groups.setdefault({expr}, []).append(v)
out = [[key, {action}] for key, group in groups.items()]'''

    def oracle(items):
        from math import ceil, floor
        keys = [(ceil if right else floor)(v/width) for v in items]
        return [[k,(len,sum,max)[op]([v for v,key in zip(items,keys) if key==k])]
                for k in dict.fromkeys(keys)]

    return desc,body,oracle,_numbers(width)


_FAMILIES = (_tags,_ledger,_rolling,_patch,_runs,_counts,_merge,_running,_rows,_lines,_crop,_bins)
_TRAIN = (
    ('Preserve the resulting order.', 'out', list),
    ('Reverse the result list.', 'out[::-1]', lambda xs: list(reversed(xs))),
    ('Sort the result with Python’s default ordering.', 'sorted(out)', sorted),
    ('Sort the result in descending Python order.', 'sorted(out, reverse=True)', lambda xs: sorted(xs)[::-1]),
)
_DEV = (
    ('Keep the two smallest outputs in ascending order, or all if fewer.',
     'sorted(out)[:2]',lambda xs: sorted(xs)[:2]),
    ('Show the two largest outputs in descending order, or all if fewer.',
     'sorted(out, reverse=True)[:2]',lambda xs: sorted(xs)[::-1][:2]),
    ('Drop the first two outputs.', 'out[2:]',lambda xs: list(v for i,v in enumerate(xs) if i>=2)),
    ('Only retain outputs at even zero-based positions.', 'out[::2]',lambda xs: [v for i,v in enumerate(xs) if i%2==0]),
    ('Reverse the list and drop its first item after reversal.', 'out[::-1][1:]',lambda xs: xs[:-1][::-1]),
)
_STYLES = (
    'Write a Python function {sig}. {task}',
    'I need this in Python. {task} Use the signature {sig}.',
    'What would the implementation of {sig} look like in Python? {task}',
    'Complete this helper with no external imports.\ndef {sig}:\n    """{task}"""',
    'Can you provide just the Python code for {sig}? {task}',
    'Python exercise\n{task}\nSubmit the entire function def {sig}:',
)
_HELD = ('Our project needs {sig} in Python. Here are the requirements. {task}',
         'Please implement this specification as a single Python definition. {task} Name it {sig}.')


def _identifiers(rng,dev):
    """Each family gets its own independent permutation, unrelated to its task grid."""
    prefixes = 'collect review list prepare report process compute build derive summarize extract make'.split()
    contexts = 'batch project client local daily team export sample import run archive order'.split()
    names = list(product(prefixes,contexts)) if not dev else [(prefix,'') for prefix in prefixes]
    rng.shuffle(names)
    return iter(names)


def _render(family,n,op,mode,dev,rng,identifier):
    kind = family.__name__[1:]
    # Only comparable outputs are sorted. Dictionaries have no natural ordering.
    if family is _patch and mode in (0,1) and dev:
        mode += 2
    end,expr,finish = (_DEV if dev else _TRAIN)[mode]
    if family is _patch and not dev and mode>=2:
        reverse = mode==3
        end = 'Stably sort the updated records by score (missing counts as zero), '+(
            'largest first.' if reverse else 'smallest first.')
        expr = f'sorted(out, key=lambda row: row.get("score", 0), reverse={reverse})'
        finish = lambda xs: sorted(xs,key=lambda row: row.get('score',0),reverse=reverse)
    prefix,context = identifier
    param = rng.choice(('inputData','rawValues','incomingRows') if dev else ('data','values','items_in','source'))
    name = 'get'+prefix.title()+kind.title() if dev else f'{prefix}_{context}_{kind}'
    sig = f'{name}({param})'
    style = rng.choice(_HELD if dev else _STYLES)
    pair = []
    contracts = []
    for right in (False,True):
        desc,body,oracle,samples = family(n,op,right)
        task = f'{desc} {end} Return the final list.'
        contracts.append(task)
        prompt = style.format(sig=sig,task=task)
        code = re.sub(r'\bdata\b',param,body+'\nreturn '+expr)
        source = f'def {sig}:\n'+indent(code,'    ')
        tests = [([items],finish(oracle(items))) for items in samples]
        pair.append((kind,prompt,source,tests))
    if pair[0][3]==pair[1][3]:
        raise ValueError(f'Ineffective contrast {kind}, {n}, {op}, {mode}')
    if not dev and rng.randrange(5)==0 and family in (_tags,_rolling,_running,_lines,_crop,_rows):
        for i, (label,prompt,source,tests) in enumerate(pair.copy()):
            wrong = pair[1-i][2]
            repair = f'Fix this Python function. {contracts[i]} Supply the full definition.\n{wrong}'
            pair[i] = (label,repair,source,tests)
    return pair


def build():
    """Return train and development examples with adjacent behavior-changing pairs."""
    tok = Tokenizer()
    seen = set()

    def split(dev):
        rng = Random(2207 if dev else 2205)
        rows = []
        naming = Random(22207 if dev else 22205)
        for family in _FAMILIES:
            identifiers = _identifiers(naming,dev)
            grid = ((v+2,v%3,v) for v in range(5)) if dev else product(range(1,13),range(3),range(4))
            for n,op,mode in grid:
                pair = _render(family,n,op,mode,dev,rng,next(identifiers))
                for _,q,a,tests in pair:
                    if normal(q) in seen or len(tests)!=10:
                        raise ValueError("Duplicate or incomplete lesson")
                    seen.add(normal(q))
                    if len(tok.encode(q))+len(tok.encode(a))+4>384:
                        raise ValueError(f'Oversized lesson {q}')
                rows.extend(pair)
        return rows

    return split(False),split(True)
