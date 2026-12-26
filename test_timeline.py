import unittest
from io import StringIO
from timeline import read_cuts, windows


class TimelineTest(unittest.TestCase):
    def test_review_export(self):
        text = "start_s,end_s,peak_s,rank,logit\n0,3.5,1,2,0.9\n11.5,16.5,14,1,1.1\n"
        self.assertEqual(read_cuts(StringIO(text)), [(0, 3.5), (11.5, 16.5)])

    def test_reject_malformed_edit_lists(self):
        for rows in ("", "1,0", "1,", "2", "-1,3", "0,inf", "nan,3", "2,5\n4,7"):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                read_cuts(StringIO("start_s,end_s\n" + rows))

    def test_overlap_and_duplicates(self):
        self.assertEqual(windows([10, 8, 8, 1]), [(0, 3.5), (5.5, 12.5)])

    def test_touching(self):
        self.assertEqual(windows([5, 10]), [(2.5, 12.5)])

    def test_empty(self):
        self.assertEqual(windows([]), [])

    def test_invalid(self):
        for t in (-1, float("nan")):
            with self.assertRaises(ValueError):
                windows([t])
