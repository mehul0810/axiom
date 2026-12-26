"""A decimal transducer. The model predicts the next digit and carry for each state."""
OPERATIONS = ("+","-","*","//","%")
STATES = 8600


def state(op,digit,other,carry):
    # Addition/subtraction take a second digit. The other cells use one
    # small multiplier or divisor across all positions of the first operand.
    if op in ("+","-"):
        if not (0<=other<10 and 0<=carry<2):
            return None
        return (200 if op=="-" else 0) + digit*20 + other*2 + carry
    if op not in ("*","//","%") or not 0<=other<=20 or not 0<=carry<20:
        return None
    if op=="*":
        return 400+digit*420+other*20+carry
    if other==0:
        return None
    return 4600+digit*400+(other-1)*20+carry


def transition(read,x,y,op):
    if not (0<=x<=999 and 0<=y<=999):
        return None
    order = range(3) if op in ("//","%") else range(2,-1,-1)
    a,b = f"{x:03}",f"{y:03}"
    carry = 0
    result = [""]*3
    for i in order:
        d,e = int(a[i]),int(b[i]) if op in ("+","-") else y
        index = state(op,d,e,carry)
        if index is None:
            return None
        prediction = read(index,d,e,carry,op)
        if prediction is None:
            return None
        digit,carry = prediction
        if not (0<=digit<=9 and 0<=carry<=19):
            return None
        result[i] = str(digit)
    if op=="%":
        return carry
    if carry and op!="//":
        return None
    return int("".join(result))


def predict(table,values,ops):
    """No arithmetic solver at inference. An unseen cell defers to the parent."""
    def read(index,*_):
        digit,carry = table[index]
        if digit<0:
            return None
        return digit,carry

    if len(ops) not in (1,2) or len(values)!=len(ops)+1:
        return None
    result = values[0]
    for op,y in zip(ops,values[1:],strict=True):
        result = transition(read,result,y,op)
        if result is None:
            return None
    return str(result)
