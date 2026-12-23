from paths17 import *
from generate import Generate
from tokenizer import BOS,EOS,USER,ASSISTANT
from assistant17 import Personal
from model import CONTEXT
import unittest
class Runtime(unittest.TestCase):
    def test_context(self):
        gen=Generate(None,tokens=48)
        history=[('previous '+str(i),'a very long reply '*30) for i in range(90)]
        prompt=gen.prompt('final',history,['name: Cynthia'])
        self.assertLessEqual(len(prompt)+48,CONTEXT)
        self.assertEqual(prompt[-1],ASSISTANT)
        self.assertEqual(prompt.count(ASSISTANT),prompt.count(USER))
        self.assertEqual(prompt.count(BOS),1)
        self.assertIn('Cynthia',gen.tok.decode(prompt))
        self.assertIn('previous 89',gen.tok.decode(prompt))
        self.assertNotIn('previous 0',gen.tok.decode(prompt))
        self.assertNotIn('Cynthia',gen.tok.decode(gen.prompt('hello',history,['Cynthia'],True)))
    def test_reset(self):
        bot=Personal(':memory:',lambda:None,lambda *args:'word')
        self.addCleanup(bot.mem.close)
        bot.command('/remember me | name | Cita')
        bot.command('/confirm')
        self.assertEqual(bot.related('Please write a line about my name.'),[])
        self.assertEqual(bot.related('Please include my name.'),['me | name | Cita'])
        self.assertEqual(bot.related('What is Java?'),[])
        bot.history=[('a','b')]
        bot.command('/forget 1')
        self.assertFalse(bot.history)
        self.assertEqual(bot.related('Please use my name.'),[])
    def test_private(self):
        bot=Personal(':memory:',lambda:None,lambda *args:'word')
        self.addCleanup(bot.mem.close)
        for fact in ('bicycle | password | fictional-value','! | owner | Ivy', 'email | name | internal'):
            bot.command('/remember '+fact)
            bot.command('/confirm')
        self.assertEqual(bot.related('Write a story about my bicycle and email.'),[])
        self.assertNotIn('fictional-value',bot.respond('Write a poem about my bicycle password'))
        self.assertFalse(bot.history)
        self.assertEqual(bot.command('/recall bicycle | password'),'fictional-value')
    def test_nomutation(self):
        bot=Personal(':memory:',lambda:None,lambda *args:'generated')
        self.addCleanup(bot.mem.close)
        for text in ('planets in solar system','I might travel to the coast.', 'What is my favorite sport?', 'My name is Chris?', 'Copy exactly: My name is Alex.'):
            bot.respond(text)
            self.assertFalse(bot.mem.view())
