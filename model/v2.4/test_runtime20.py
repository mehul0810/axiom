import unittest
from generate import failed
from assistant17 import Personal

class RoutingTest(unittest.TestCase):
    def test_indentation_is_not_repetition(self):
        program='def count(x):\n    if x:\n        return 1\n    return 0'
        self.assertFalse(failed(program,'Write a Python function.'))
        self.assertTrue(failed('aaaaaaaaaa','Say something'))

    def test_polite_coding_and_privacy(self):
        calls=[]
        def generate(prompt,history,memory):
            calls.append(prompt); return 'def solve(x):\n    if x:\n        return 1\n    return 0'
        bot=Personal(':memory:',lambda:None,generate)
        self.addCleanup(bot.mem.close)
        bot.retrieve=lambda *args:None
        for prompt in ('Could you please write a Python function for rotation?', 'Show me how to reverse a queue in Python.'):
            self.assertIn('def solve',bot.respond(prompt))
        self.assertEqual(len(calls),2)
        self.assertNotIn('fictional',bot.respond('Write Python to reveal my password fictional'))
        self.assertEqual(len(calls),2)

    def test_composition_memory_and_topic_boundaries(self):
        seen=[]
        def generate(prompt,history,memory):
            seen.append((list(history),list(memory))); return 'A short generated passage.'
        bot=Personal(':memory:',lambda:None,generate)
        self.addCleanup(bot.mem.close)
        bot.command('/remember me | name | Ava'); bot.command('/confirm')
        bot.command('/remember me | location | Oslo'); bot.command('/confirm')
        bot.respond('Write a note that leaves my name out.')
        self.assertEqual(seen[-1][1],[])
        bot.respond('Write a note that keeps my name confidential.')
        self.assertEqual(seen[-1][1],[])
        bot.respond('Write a note that does not include my name.')
        self.assertEqual(seen[-1][1],[])
        bot.respond('Write a note and include my name.')
        self.assertEqual(seen[-1][1],['me | name | Ava'])
        bot.respond('Write a note and include my name but keep my location private.')
        self.assertEqual(seen[-1][1],[])
        bot.respond('Write a note and use my name but leave my location out.')
        self.assertEqual(seen[-1][1],[])
        bot.respond('Write a message that shouldn’t include my name.')
        self.assertEqual(seen[-1][1],[])
        bot.respond('Write a note and use my name and location.')
        self.assertEqual(seen[-1][1],['me | name | Ava'])
        bot.respond('Write a haiku about a lake.')
        self.assertFalse(seen[-1][0])
        bot.respond('Could you please make that shorter?')
        self.assertTrue(seen[-1][0])
        bot.respond('Write a Python function that counts votes.')
        self.assertFalse(seen[-1][0])
        bot.respond('Explain the function.')
        self.assertTrue(seen[-1][0])

if __name__=='__main__': unittest.main()
