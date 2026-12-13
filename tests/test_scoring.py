import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicecloner import scoring as S  # noqa: E402


class Numbers(unittest.TestCase):
    def test_pair_style(self):
        self.assertEqual(S.spell_numbers("GTX 1050"), "GTX ten fifty")
        self.assertEqual(S.spell_numbers("in 1999"), "in nineteen ninety-nine")
        self.assertEqual(S.spell_numbers("1005"), "ten oh five")
        self.assertEqual(S.spell_numbers("1900"), "nineteen hundred")

    def test_cardinal_cases(self):
        self.assertEqual(S.spell_numbers("2000"), "two thousand")
        self.assertEqual(S.spell_numbers("2005"), "two thousand five")
        self.assertEqual(S.spell_numbers("42"), "forty-two")
        self.assertEqual(S.spell_numbers("12,500"), "twelve thousand five hundred")
        self.assertEqual(S.spell_numbers("1050", "cardinal"), "one thousand fifty")

    def test_decimal_percent_ordinal(self):
        self.assertEqual(S.spell_numbers("3.5"), "three point five")
        self.assertEqual(S.spell_numbers("50%"), "fifty percent")
        self.assertEqual(S.spell_numbers("the 21st"), "the twenty-first")


class Scoring(unittest.TestCase):
    def test_perfect(self):
        self.assertEqual(S.score("hello there world", "Hello there, world."), 1.0)

    def test_numbers_match_both_ways(self):
        self.assertEqual(S.score("the GTX ten fifty is old", "The GTX 1050 is old."), 1.0)
        self.assertEqual(S.score("it has one thousand fifty items", "it has 1050 items"), 1.0)

    def test_bad_take_scores_low(self):
        self.assertLess(S.score("the quick brown fox jumps", "blah blah"), 0.5)


class Script(unittest.TestCase):
    def test_vo_format_and_plain(self):
        ls = S.parse_script("VO [calm]: Hello there.\nVO: No mood here.\n\nplain line")
        self.assertEqual([(l.mood, l.text, l.para) for l in ls],
                         [("calm", "Hello there.", 0), (None, "No mood here.", 0), (None, "plain line", 1)])

    def test_token_cap_formula(self):
        self.assertEqual(S.max_new_tokens(10), int(12 * (4 + 6.0) * 1.7))


class Align(unittest.TestCase):
    def test_lines_get_times(self):
        words = [("Hello", 0.0, 0.4), ("there", 0.4, 0.8), ("good", 1.2, 1.5), ("night", 1.5, 2.0)]
        r = S.align_lines(["Hello there", "good night"], words, 2.0)
        self.assertEqual(r, [(0.0, 0.8), (1.2, 2.0)])

    def test_missing_line_is_interpolated(self):
        words = [("Hello", 0.0, 0.5), ("night", 1.5, 2.0)]
        r = S.align_lines(["Hello", "something unheard", "night"], words, 2.0)
        self.assertEqual(len(r), 3)
        self.assertTrue(r[0][1] <= r[1][0] <= r[1][1] <= r[2][0] + 1e-9)


if __name__ == "__main__":
    unittest.main()
