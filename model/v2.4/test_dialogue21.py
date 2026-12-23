import unittest
from assistant17 import Personal,UNKNOWN

class DialogueRoutingTest(unittest.TestCase):
    def make_bot(self):
        calls=[]
        def generate(text,history,memory):
            calls.append((text,list(history),list(memory)))
            return 'A short draft.'
        bot=Personal(':memory:',lambda:None,generate)
        bot.retrieve=lambda text,*args:'A sourced explanation.'
        self.addCleanup(bot.mem.close)
        return bot,calls

    def test_public_question_not_hidden_by_personal_memory(self):
        bot,_=self.make_bot()
        before=bot.respond('Tell me about thermal expansion.')
        bot.command('/remember me | name | Quince');bot.command('/confirm')
        after=bot.respond('Tell me about thermal expansion.')
        self.assertEqual(before,'A sourced explanation.')
        self.assertEqual(before,after)
        self.assertEqual(bot.command('/recall me | name'),'Quince')

    def test_public_questions_do_not_reveal_saved_facts(self):
        bot,_=self.make_bot()
        bot.command('/remember me | name | Quince');bot.command('/confirm')
        bot.command('/remember me | location | Razzmatazz');bot.command('/confirm')
        bot.command('/remember me | home | Budapest');bot.command('/confirm')
        for text in ('Tell me about name recognition.', 'Give me a name for a dog.',
                     'Tell me about location tracking.', 'Show me the location of Romania.',
                     'Explain what a name is.', 'What does name mean?',
                     'Which name sounds best?', 'What is name resolution?',
                     'Can you tell me about name recognition?',
                     'Could you give me a name for a dog?',
                     'Can you show me the location of Romania?',
                     'Please can you tell me about name recognition?',
                     'Now tell me about location tracking.',
                     'Would you mind telling me about location tracking?',
                     'Can you give me a name for my dog?',
                     'Tell me about my location settings.',
                     'Why should I share my name?', 'Do not tell me my name.'):
            answer=bot.respond(text)
            self.assertNotIn('Quince',answer)
            self.assertNotIn('Razzmatazz',answer)
        self.assertEqual(bot.respond('What is my location?'),'Razzmatazz')
        self.assertEqual(bot.respond('What is my home?'),'Budapest')
        self.assertEqual(bot.respond('What was my home?'),'Budapest')
        self.assertEqual(bot.respond('Who am I?'),'Quince')

    def test_object_query_scopes_evidence(self):
        bot,_=self.make_bot()
        bot.command('/remember me | location | Razzmatazz');bot.command('/confirm')
        bot.command('/remember helmet | location | loft');bot.command('/confirm')
        for text in ('Where is the helmet?', 'Can you tell me about location tracking?',
                     'Where is the helmet shop?', 'Where can I buy the helmet?',
                     'Where is the helmet manufacturer based?'):
            self.assertNotIn('Razzmatazz',bot.respond(text))
            if text!='Where is the helmet?': self.assertNotIn('loft',bot.respond(text))
        self.assertEqual(bot.command('/recall helmet | location'),'loft')

    def test_contextual_favorite_and_object_queries(self):
        bot,_=self.make_bot()
        bot.mem.register({'subject':'green mug','relation':'location','value':'shed'})
        bot.mem.register({'subject':'drink','relation':'favorite','value':'coffee'})
        self.assertEqual(bot.respond('Do you know where I put my mug?'),'shed')
        self.assertEqual(bot.respond('Where do I keep my mug?'),'shed')
        self.assertEqual(bot.respond('Can you tell me where I put my mug?'),'shed')
        self.assertEqual(bot.respond('Which drink do I like best?'),'coffee')
        bot.mem.register({'subject':'blue mug','relation':'location','value':'loft'})
        self.assertNotIn(bot.respond('Where is my mug?'),('shed','loft'))

    def test_ambiguous_draft_revision_does_not_write_a_name(self):
        bot,_=self.make_bot()
        bot.command('/remember me | name | Ana');bot.command('/confirm')
        bot.mem.focus=[('me','name')]
        bot.respond('Make that shorter.')
        self.assertEqual(bot.command('/recall me | name'),'Ana')

    def test_contracted_retraction_removes_only_matching_fact(self):
        bot,_=self.make_bot()
        bot.mem.register({'subject':'lantern','relation':'location','value':'den'})
        bot.mem.register({'subject':'kite','relation':'location','value':'loft'})
        bot.deny('The lantern isn’t in the den anymore.')
        self.assertEqual(bot.mem.view(),[{'subject':'kite','relation':'location','value':'loft'}])

    def test_past_denial_does_not_delete_current_fact(self):
        bot,_=self.make_bot()
        bot.mem.register({'subject':'lantern','relation':'location','value':'den'})
        bot.deny('The lantern wasn’t in the den yesterday.')
        self.assertEqual(bot.mem.view()[0]['value'],'den')
        bot.deny('The lantern was never in the den.')
        self.assertEqual(bot.mem.view()[0]['value'],'den')
        bot.deny('The lantern was no longer in the den.')
        self.assertEqual(bot.mem.view()[0]['value'],'den')

    def test_unmatched_retraction_does_not_create_positive_evidence(self):
        bot,_=self.make_bot()
        self.assertTrue(bot.reader.ingest('The kite is in the loft.'))
        bot.mem.register({'subject':'kite','relation':'location','value':'loft'})
        before=list(bot.reader.edges)
        bot.deny('The lantern isn’t in the den anymore.')
        self.assertEqual(bot.reader.edges,before)
        self.assertEqual(bot.mem.view()[0]['value'],'loft')

    def test_retraction_removes_stale_evidence(self):
        bot,_=self.make_bot()
        self.assertTrue(bot.reader.ingest('The lantern is in the den.'))
        bot.mem.register({'subject':'lantern','relation':'location','value':'den'})
        bot.deny('The lantern isn’t in the den anymore.')
        self.assertFalse(bot.reader.edges)
        self.assertFalse(bot.mem.view())

    def test_focused_color_update_uses_existing_palette(self):
        bot,_=self.make_bot()
        class Approved:
            def inspect(self,text): return None,None,1.0
        bot.model=lambda:Approved()
        bot.mem.register({'subject':'color','relation':'favorite','value':'cyan'})
        bot.mem.focus=[('color','favorite')]
        bot.respond('Make that pink.')
        self.assertEqual(bot.mem.view()[0]['value'],'pink')

    def test_topic_switch_clears_task_history_not_saved_facts(self):
        bot,calls=self.make_bot()
        bot.command('/remember me | name | Quince');bot.command('/confirm')
        bot.respond('Write a note about an old project.')
        bot.respond('New topic: write a note to a neighbor.')
        self.assertEqual(calls[-1][1:],([],[]))
        bot.respond('Make it shorter.')
        self.assertEqual(len(calls[-1][1]),1)
        self.assertEqual(bot.command('/recall me | name'),'Quince')

    def test_personal_question_does_not_search(self):
        bot,calls=self.make_bot();searched=[]
        bot.retrieve=lambda *args:searched.append(args) or 'public result'
        bot.respond('What is my favorite sport?')
        self.assertFalse(searched)
        self.assertFalse(calls)

if __name__=='__main__': unittest.main()
