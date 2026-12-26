"""Simple development checks to complement the harder held-out story families."""

from . import arithmetic

# Short, original developer probes. Never use for fitting or report as independent.
CHECKS = (
    ("Sam put 7 tins on the shelf and 8 in a crate.",
     "How many tins went on the shelf?",0,"How many tins are there altogether?",(0,1,"+"),15),
    ("The school had 40 books. It lent out 13 books.",
     "How many books did the school lend?",1,"How many books are left?",(0,1,"-"),27),
    ("Each of 6 tables held 7 cups.",
     "How many tables were there?",0,"How many cups were there in all?",(0,1,"*"),42),
    ("Lee split 24 buns equally among 6 friends.",
     "How many friends received buns?",1,"How many buns did each friend get?",(0,1,"//"),4),
    ("The blue bag has 8 pens. The green bag has 4 pens.",
     "How many pens are in the blue bag?",0,
     "How many more pens are in the blue bag than the green bag?",(0,1,"-"),4),
    ("I brought 4 packs with 8 rolls each. I gave away 9 rolls.",
     "How many rolls did I give away?",2,"How many rolls do I have now?",(0,1,"*",2,"-"),23),
    ("Mai sorted 12 old jars and 15 new jars.",
     "How many jars were new?",1,"What was the total number of jars?",(0,1,"+"),27),
    ("A runner meant to cover 18 miles. She stopped after 11 miles.",
     "How many miles did she plan to run?",0,"How many miles remained?",(0,1,"-"),7),
    ("The team shared 42 rewards evenly among 7 winners.",
     "What was the number of winners?",1,"How many rewards did each winner receive?",(0,1,"//"),6),
    ("I packed 10 envelopes with 3 postcards each.",
     "How many envelopes did I pack?",0,"How many postcards did I pack altogether?",(0,1,"*"),30),
    ("Jo has 19 buttons and Eli has 26 buttons.",
     "How many buttons does Eli have?",1,"What is the difference in their button counts?",(1,0,"-"),7),
    ("At dawn there were 17 geese on a lake. Another 14 geese arrived.",
     "How many geese arrived?",1,"How many geese are there now?",(0,1,"+"),31),
)


def examples():
    for story,copy,index,calc,program,expected in CHECKS:
        facts = arithmetic.numbers(story)
        if arithmetic.execute(facts,program) != expected:
            raise ValueError("Invalid developer check")
        for kind,q,a in (("extract",copy,facts[index]),("compute",calc,expected)):
            yield kind,story+" "+q+" Give digits only.",str(a)
