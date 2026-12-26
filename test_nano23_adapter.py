"""Decoder contract, quality controls, exact formatting and abstention."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))

from model.nano import __main__ as nano
from model.nano23 import prepare, router, runtime, transform, transform_data, writing, writing_data


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.writing = writing.fit(writing_data.training())
        cls.lists = transform.fit(transform_data.training())

    def test_all_targets(self):
        for module, data, state in ((transform,transform_data,self.lists),(writing,writing_data,self.writing)):
            for _,q,a in data.training():
                self.assertEqual(module.predict(state,q),a)

    def test_preserve_slots(self):
        self.assertEqual(writing.predict(self.writing,"Draft a friendly reminder: The tour starts at 4 pm today."),
                         "Just a reminder that the tour starts at 4 pm today.")
        self.assertEqual(writing.predict(self.writing,"Ask Amira to share the plans by noon."),
                         "Amira, could you please share the plans by noon?")
        for text in ("Ask Eli to send the notes in two sentences.","Ask Eli to send a\tticket.",
                     "Ask James to send the report by four and do not mention the report.",
                     "Write a reminder: Please confirm the event is at noon.",
                     "Ask Eli to send the notes.\x00", "Write a reminder: Join us at the library tomorrow.",
                     "Write a reminder: Please bring a coat today.", "Write a reminder: The tour is on Tuesday. Omit dates."):
            self.assertIsNone(writing.predict(self.writing,text))
        with self.assertRaises(ValueError):
            writing_data.verify("reminder","The concert is tomorrow.","Just a reminder that the concert is today.")

    def test_sequence_composition(self):
        self.assertEqual(transform.predict(self.lists,"Sort alphabetically, then remove duplicates as a JSON array: dog, cat, dog"),
                         '["cat","dog"]')
        self.assertEqual(transform.predict(self.lists,'Given [1,2,3], reverse the list joined with "  ".'),"3  2  1")
        self.assertEqual(transform.predict(self.lists,'Keep only odd numbers then sort descending as JSON: [1,5,4,3]'),
                         "[5,3,1]")
        for text in ('Given [1,2], reverse the list joined with "\x00".','Given [1], return the second item.',
                     'Given [1, -2], keep positive numbers and keep negative numbers as JSON.',
                     'Sort ascending as JSON: 012, 999','Return only the maximum: [1,true]',
                     'Sort the numbers as JSON: [1,"2"]', 'Return only the range: [1,7]',
                     'Return only the first item: [1,2] then skip a line.', 'Sort ascending as JSON: '+str(list(range(33)))):
            self.assertIsNone(transform.predict(self.lists,text),text)

    def test_pair_filter(self):
        pair = [("a","one","X"),("a","two","Y")]
        denied = Mock()
        denied.matches = lambda text:text=="Y"
        self.assertFalse(prepare.admissible(pair,denied,set()))
        self.assertFalse(prepare.admissible(pair,denied,{"one"}))
        with self.assertRaises(ValueError):
            prepare.admissible(pair[:1]*2,denied,set())

    def test_veto(self):
        self.assertFalse(router.accepts([0.2]*5,"reading"))
        self.assertFalse(router.accepts([0.84,0.11,0.01,0.03,0.01],"reading"))
        self.assertFalse(router.accepts([0,0.5,0,0,0.5],"reading"))
        self.assertTrue(router.accepts([0.1,0.85,0.03,0.01,0.01],"reading"))
        self.assertFalse(router.accepts([0.91,0.09,0,0,0],"reading"))
        self.assertFalse(router.accepts([0.25,0.2,0.55,0,0],"reading"))
        self.assertFalse(router.accepts([0,0.04,0.96,0,0],"reading"))

    def test_skip_existing_actions_and_preserve_generation(self):
        tok = nano.Tokenizer()
        prompt = "Ask Vera to sign the form."
        parent = Mock()
        net = runtime.Decoder(parent,None,dict(writing=self.writing,reading={},transform=self.lists,program={}))
        with patch.object(router,"eligible",return_value=True) as check:
            for route in ("instruction","program"):
                parent.decide.return_value = (route,"unchanged")
                self.assertEqual(net.propose(prompt),runtime.INHERIT)
            self.assertEqual(net.propose("Unknown context."),runtime.INHERIT)
            check.assert_not_called()
            parent.decide.return_value = ("fallback",None)
            self.assertEqual(net.propose(prompt),("writing","Vera, could you please sign the form?"))
            check.return_value = False
            ids = nano.prompt_ids(tok,prompt,90)
            with patch.object(runtime.generator,"generate_counted",return_value=("prior",True,2,"fallback")) as generate:
                self.assertEqual(runtime.generate_counted(None,net,tok,ids,90),("prior",True,2,"fallback"))
                generate.assert_called_once_with(None,parent,tok,ids,90)

    def test_budget(self):
        tok = nano.Tokenizer()
        text = "Please return the smallest value."
        self.assertEqual(runtime.completion(tok,text,"reading",1),(tok.decode(tok.encode(text)[:1]),False,1,"reading"))
        self.assertEqual(runtime.completion(tok,text,"reading",384),(text,True,len(tok.encode(text))+1,"reading"))
