import unittest
from task_routing import classify
from assistant17 import Personal, UNKNOWN

class TaskRoutingTest(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        self.answer='Try a small sketch of a leaf.'
        def generate(text,history,memory):
            self.calls.append((text,list(history),list(memory)))
            return self.answer
        self.bot=Personal(':memory:',lambda:None,generate)
        self.bot.retrieve=lambda *_:None
        self.addCleanup(self.bot.mem.close)

    def test_compound_request_and_followup_keep_constraints(self):
        self.bot.respond('I need to make a small gift.')
        self.bot.respond('I have ten minutes. What could I make?')
        self.bot.respond('Actually, I only have paper.')
        self.assertEqual(self.bot.route,'decoder task')
        self.assertEqual([item[0] for item in self.calls[-1][1]],
                         ['I need to make a small gift.', 'I have ten minutes. What could I make?'])
        self.assertEqual(self.calls[-1][2],[])
        self.assertEqual(self.bot.mem.view(),[])

    def test_abstention_preserves_request_but_not_an_invented_reply(self):
        self.answer=''
        self.assertEqual(self.bot.respond('Can you suggest a quick activity?'),UNKNOWN)
        self.assertEqual(self.bot.route,'abstain task')
        self.answer='Try drawing a leaf.'
        self.bot.respond('Something shorter.')
        self.assertEqual(self.calls[-1][1],[('Can you suggest a quick activity?','')])

    def test_explicit_switch_reset_and_factual_questions(self):
        self.bot.respond('Can you suggest something to draw?')
        self.assertEqual(self.bot.respond('New topic: what is 7 times 8?'),'56')
        self.assertEqual(self.bot.task_history,[])
        self.bot.respond('Any ideas for a drawing?')
        self.bot.command('/reset')
        self.assertEqual(self.bot.task_history,[])
        before=len(self.calls)
        self.bot.respond('What is the serial number of my laptop?')
        self.assertEqual(len(self.calls),before)

    def test_saved_facts_do_not_enter_task_context(self):
        self.bot.command('/remember me | name | Fictionalname')
        self.bot.command('/confirm')
        self.bot.respond('Can you help me plan an afternoon?')
        self.bot.respond('What if I only have an hour?')
        self.assertTrue(all('Fictionalname' not in repr(call) for call in self.calls))
        self.assertEqual(self.bot.command('/recall me | name'),'Fictionalname')

    def test_opening_is_a_request_to_converse(self):
        self.assertEqual(classify('Mind if I ask you a question?'),'opening')
        self.assertIsNone(classify('Where did I leave my notebook?'))
        self.assertIsNone(classify('What year was the building completed?'))
        self.assertIsNone(classify('Can you suggest an activity? What year was the building completed?'))
        self.assertIsNone(classify('Actually, what about my name?',active_task=True))
        self.assertIsNone(classify('Please what about my home?',active_task=True))

    def test_copy_precedes_a_request_embedded_in_payload(self):
        out=self.bot.respond('Repeat exactly: Hello. Any suggestions?')
        self.assertIn('Hello. Any suggestions?',out)
        self.assertEqual(self.bot.route,'copy')
        self.assertEqual(self.calls,[])

    def test_revisions_use_task_history_without_guessing_personal_facts(self):
        self.bot.respond('Suggest a quick meal.')
        self.bot.respond('Rewrite it without nuts.')
        self.assertEqual(len(self.calls[-1][1]),1)
        self.bot.respond('Can you suggest a cheaper one?')
        self.assertEqual(len(self.calls[-1][1]),2)
        before=len(self.calls)
        self.bot.respond('What about my favorite drink?')
        self.assertEqual(len(self.calls),before)
