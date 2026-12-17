import unittest
from retrieval import LegalIndex, tokens

class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.index = LegalIndex([
            {"prompt":"Kira nedir?", "response":"Kira sözleşmesi"},
            {"prompt":"Ceza nedir?", "response":"Ceza hukuku"}])
    def test_ranking(self):
        self.assertEqual(self.index.search("KİRA")[0]["id"], 1)
    def test_no_match(self):
        self.assertEqual(self.index.search("xyzabc"), [])
    def test_turkish(self):
        self.assertEqual(tokens("I İ"), ["ı", "i"])

if __name__ == "__main__":
    unittest.main()
