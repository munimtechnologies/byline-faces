# Copyright 2026 Munim, Inc. (MV2). Licensed under the Apache License, Version 2.0 (Apache-2.0).
# Made with AI agents working for MV2 of Munim, Inc.
"""Re-run the published grader (grade_surveys12.py, v0.5.1, released before any data) on the
run-1 output files and check that results/run1-2026-11-30/grades.json reports exactly what the
grader says. Standard library only, no network."""
import json
import os
import unittest

import grade_surveys12 as g

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "results", "run1-2026-11-30")


def load(*parts):
    with open(os.path.join(RUN, *parts), encoding="utf-8") as fh:
        return json.load(fh)


class Survey1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = g.grade_survey1(load("survey1", "calibration.json"),
                                  load("survey1", "negatives.json"),
                                  load("survey1", "summary.json"))["predictions"]
        cls.claimed = load("grades.json")["survey1"]

    def test_verdicts(self):
        for key in ("P1", "P1b", "P2", "P3", "P4", "P5", "P6", "P7", "P8"):
            with self.subTest(key=key):
                self.assertEqual(self.res[key]["verdict"], self.claimed[key]["verdict"])

    def test_counts(self):
        for key in ("P3", "P4", "P7"):
            with self.subTest(key=key):
                self.assertEqual(self.res[key]["k"], self.claimed[key]["k"])
                self.assertEqual(self.res[key]["n"], self.claimed[key]["n"])
        a = self.res["P5"]["test_a_unique"]
        self.assertEqual((a["k"], a["n"], a["verdict"]), (11, 1487, "true"))
        self.assertEqual(self.res["P6"]["persona_single_face"], 0)
        self.assertEqual(self.res["P8"]["n"], 0)

    def test_rates(self):
        self.assertAlmostEqual(self.res["P1"]["share"], self.claimed["P1"]["share"], places=4)
        self.assertAlmostEqual(self.res["P1b"]["share"], self.claimed["P1b"]["share"], places=4)
        self.assertEqual(self.res["P2"]["test_a"]["verdict"], "true")
        self.assertEqual(self.res["P2"]["test_b"]["verdict"], "false")

    def test_intervals(self):
        for got, want in ((self.res["P4"]["wilson95"], self.claimed["P4"]["wilson95"]),
                          (self.res["P5"]["test_a_unique"]["wilson95"],
                           self.claimed["P5"]["test_a_unique"]["wilson95"]),
                          (self.res["P3"]["wilson95"], self.claimed["P3"]["wilson95"])):
            for x, y in zip(got, want):
                self.assertAlmostEqual(x, y, delta=2e-4)


class Survey2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = g.grade_survey2(load("eras", "calibration_cf.json"),
                                  load("eras", "eras_summary.json"),
                                  load("eras", "summary.json"))["predictions"]
        cls.claimed = load("grades.json")["survey2"]

    def test_verdicts(self):
        for key in ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"):
            with self.subTest(key=key):
                self.assertEqual(self.res[key]["verdict"], self.claimed[key]["verdict"])

    def test_counts(self):
        self.assertEqual((self.res["E6"]["k"], self.res["E6"]["n"]), (0, 21))
        self.assertEqual((self.res["E7"]["persona"]["k"], self.res["E7"]["persona"]["n"]), (0, 3))
        self.assertEqual(self.res["E7"]["cf_only"], 0)
        self.assertEqual(self.res["E2"]["stylegan"]["verdict"], "true")
        self.assertEqual(self.res["E3"]["ffhq"]["verdict"], "true")
        for x, y in zip(self.res["E6"]["wilson95"], self.claimed["E6"]["wilson95"]):
            self.assertAlmostEqual(x, y, delta=2e-4)


class Survey4(unittest.TestCase):
    def test_grades_copied_as_is(self):
        own = load("timeline", "timeline_grades.json")["grades"]
        self.assertEqual(own, load("grades.json")["survey4"])


if __name__ == "__main__":
    unittest.main()
