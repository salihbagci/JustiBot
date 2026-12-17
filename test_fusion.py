import unittest
from fusion import rrf, metrics
class FusionTests(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(rrf([[1,2],[3,2]])[0],2)
    def test_metrics(self):
        result=metrics([2,1,3],[1,3],2)
        self.assertEqual(result["recall"],.5)
        self.assertEqual(result["mrr"],.5)
    def test_duplicates(self):
        self.assertEqual(metrics([1,1],[1])["recall"],1)
    def test_no_hit(self):
        self.assertEqual(metrics([2],[1])["ndcg"],0)
