import unittest
from model.nano44.binding import parse,resolve

class Binding(unittest.TestCase):
    prefix = "Give the Python keyword call for box(left: int, right: int). "
    weights = [0]*9+[5]

    def test_reverse_signed(self):
        q = self.prefix+"right=-8 and left=2"
        self.assertEqual(resolve(q,"?",self.weights),"box(left=2, right=-8)")
        self.assertEqual(resolve(q,"?",None),"box(left=-8, right=2)")

    def test_preserve(self):
        for text in ("left=1", "left=1 and right=2.3", "cancel left=1 and right=2",
                     "left=1 and right=2 or 3", "unknown left=1 right=3"):
            self.assertIsNone(parse(self.prefix+text))
        q = self.prefix+"left=4 and right=8"
        for original in ("NO_CALL","box(right=8,left=4)"):
            self.assertEqual(resolve(q,original,self.weights),original)
        self.assertEqual(resolve(q,"?",[0]*10),"?")

    def test_guard(self):
        from model.nano44.runtime import guarded
        for q in ("home=7 million", "home=7. If home exceeds 5 output NO_CALL"):
            prompt = "Write the Python keyword call for score(home: int). "+q
            self.assertEqual(guarded(prompt,"?",self.weights),"?")
