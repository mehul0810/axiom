import unittest
import mlx.core as mx
from tokenizer import Tokenizer,EOS
from generate import Generate
from assistant17 import Personal

class FakeDecoder:
    def __init__(self,tokens): self.tokens=iter(tokens)
    def __call__(self,ids,cache,only_last):
        token=next(self.tokens)
        return mx.expand_dims(mx.expand_dims(mx.where(mx.arange(16384)==token,100.,-100.),0),0),None

class GenerationTest(unittest.TestCase):
    def test_multiline_code_and_tabs_are_available(self):
        tok=Tokenizer(); expected='def demo(x):\n\treturn x + 1\n'
        ids=tok.encode(expected)
        actual=Generate(FakeDecoder(ids+[EOS]),tokens=len(ids)+1,temp=0)('A function')
        self.assertEqual(actual,'def demo(x):\n    return x + 1')

    def test_followup_context(self):
        calls=[]
        def respond(text,history,memory):
            calls.append((text,list(history))); return 'Here is a draft.'
        bot=Personal(':memory:',lambda:None,respond)
        self.addCleanup(bot.mem.close)
        bot.retrieve=lambda *a:None
        bot.respond('Write a Python function for rotating rows.')
        bot.respond('Write a faster variant of that function.')
        self.assertEqual(len(calls),2)
        self.assertEqual(len(calls[1][1]),1)
        bot.respond('Can you write a Python function for rotating rows?')
        self.assertEqual(len(calls),3)
        bot.respond('Can you make it shorter?')
        self.assertEqual(len(calls),4)

    def test_revision_does_not_change_personal_memory(self):
        received=[]
        def respond(text,history,memory):
            received.append(list(memory)); return 'A concise story.'
        bot=Personal(':memory:',lambda:None,respond)
        self.addCleanup(bot.mem.close)
        bot.command('/remember me | name | Ava'); bot.command('/confirm')
        bot.respond('Write a story about Pluto.')
        bot.respond('Make that shorter.')
        self.assertEqual(bot.command('/recall me | name'),'Ava')
        bot.respond('Write a story without mentioning my name.')
        self.assertEqual(received[-1],[])
        bot.respond('Write a story about my name.')
        bot.respond('Make that shorter.')
        self.assertEqual(bot.command('/recall me | name'),'Ava')
        bot.respond('Write a story but don’t use my name.')
        self.assertEqual(received[-1],[])
        bot.respond('Write a story about Pluto.')
        bot.respond('Actually, make that shorter.')
        self.assertEqual(bot.command('/recall me | name'),'Ava')
        self.assertEqual(bot.respond('Write only the word: banana'),'banana')
        self.assertNotIn('fictional',bot.respond('Write the text: password fictional'))

if __name__=='__main__': unittest.main()
