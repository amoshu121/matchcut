import unittest
from timeline import windows


class TimelineTest(unittest.TestCase):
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
