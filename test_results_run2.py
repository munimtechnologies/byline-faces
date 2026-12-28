# Copyright 2026 Munim, Inc. (MV2). Licensed under the Apache License, Version 2.0 (Apache-2.0).
# Made with AI agents working for MV2 of Munim, Inc.
"""Re-run the published graders (grade_atlas.py 0.4.1 and grade_surveys12.py 0.5.1, both
released before any data) on the run-2 output files, and check that
results/run2-2026-12-07/grades.json reports exactly what the graders say. Also checks the
review-1 files written by review_blind.py. Standard library only, no network."""
import json
import os
import unittest

import grade_atlas as ga
import grade_surveys12 as g

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "results", "run2-2026-12-07")
REVIEW = os.path.join(HERE, "results", "review1-2026-12-15")


def load(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as fh:
        return json.load(fh)


def load_jsonl(*parts):
    out = []
    with open(os.path.join(*parts), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


CLAIMED = load(RUN, "grades.json")


class Atlas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = ga.grade(load(RUN, "atlas", "atlas_summary.json"),
                           load_jsonl(RUN, "atlas", "atlas_faces.jsonl"))["predictions"]

    def test_verdicts(self):
        for key, want in CLAIMED["atlas"].items():
            with self.subTest(key=key):
                self.assertEqual(self.res[key]["verdict"], want["verdict"])

    def test_counts(self):
        self.assertEqual(self.res["A2"]["cases_with_persona_faces"], 3)
        self.assertEqual((self.res["A5"]["k"], self.res["A5"]["n"]), (2, 6))
        self.assertEqual((self.res["A9"]["k"], self.res["A9"]["n"]), (3, 7))
        self.assertTrue(self.res["A4"]["matches_job_summary"])


class Survey2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = g.grade_survey2(load(RUN, "eras", "calibration_cf.json"),
                                  load(RUN, "eras", "eras_summary.json"),
                                  load(RUN, "eras", "summary.json"))["predictions"]

    def test_verdicts(self):
        for key, want in CLAIMED["survey2"].items():
            with self.subTest(key=key):
                self.assertEqual(self.res[key]["verdict"], want["verdict"])

    def test_e5(self):
        e5 = self.res["E5"]
        self.assertEqual(e5["outcome"], "null")
        self.assertAlmostEqual(e5["diff_t95"], 0.0646, places=3)
        self.assertEqual(e5["n_primary"]["A"], 215)
        self.assertEqual(e5["n_primary"]["B_new"], 27)

    def test_counts(self):
        self.assertEqual((self.res["E4"]["k"], self.res["E4"]["n"]), (0, 215))
        self.assertEqual((self.res["E6"]["k"], self.res["E6"]["n"]), (0, 69))


class Survey4(unittest.TestCase):
    def test_grades_copied_as_is(self):
        own = load(RUN, "timeline", "timeline_grades.json")["grades"]
        self.assertEqual(own, CLAIMED["survey4"])


class Review1(unittest.TestCase):
    def test_review_files(self):
        s = load(REVIEW, "review_summary.json")
        self.assertEqual(s["gate"]["right"], 24)
        self.assertTrue(s["gate"]["passed"])
        self.assertEqual(s["by_kind"]["flag"]["gan"], 0)
        self.assertEqual(s["detector"]["flag"]["flagged"], 0)
        self.assertEqual([s["predictions"][k]["verdict"] for k in ("R1", "R2", "R3")],
                         ["false", "true", "true"])
        gr = load(REVIEW, "grades_survey1_review.json")
        self.assertEqual(gr["P5"]["verdict"], "true")
        self.assertEqual((gr["P5"]["reviewed_sites"]["k"], gr["P5"]["reviewed_sites"]["n"]),
                         (0, 475))


if __name__ == "__main__":
    unittest.main()
