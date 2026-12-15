# Copyright 2026 Munim, Inc. (MV2). Licensed under the Apache License, Version 2.0 (Apache-2.0).
# Made with AI agents working for MV2 of Munim, Inc.
"""Tests for review_blind.py on made-up inputs (standard library only, no network, no images
decoded). The last class runs build, the detector step and score end to end in a temporary
folder and checks the P5 re-grade against the published grader's rule."""
import hashlib
import json
import os
import tempfile
import unittest

import review_blind as rb

CTRL = "control:we-news (site labels its writers AI agents)"
JPEG = b"\xff\xd8\xff"


def img(tag):
    return JPEG + tag.encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fake_png(data):
    return b"\x89PNG\r\n\x1a\n" + data[3:]


def control_rows(n=700):
    """Even rows are real FFHQ (label 0), odd rows StyleGAN (label 1), plus rows to ignore."""
    for i in range(n):
        if i == 5:
            yield 2, img("other-label")
        yield i % 2, img("ctl-%d-%d" % (i % 2, i // 2))


def make_survey_out(folder):
    """Four flagged population headshots (two on one site), with look-alike records that must
    not be selected. Returns the flagged images in the order written."""
    os.makedirs(os.path.join(folder, "flagged", "population"))
    hosts = ["a.example", "a.example", "b.example", "c.example"]
    records, flagged = [], []
    for i, host in enumerate(hosts):
        data = img("flag-%d" % i)
        h = sha(data)
        rel = "flagged/population/%s.jpg" % h[:16]
        with open(os.path.join(folder, "flagged", "population", h[:16] + ".jpg"), "wb") as fh:
            fh.write(data)
        rec = {"group": "population", "host": host, "sha256": h, "geom": {"x": 1},
               "aligned": True, "centred_level": False, "author_page": "p%d" % i}
        if i != 3:                       # the last one is found by file name instead
            rec["saved"] = rel
        records.append(rec)
        flagged.append(data)
    first = records[0]
    records.append(dict(first, author_page="another-page"))              # same picture again
    records.append({"group": "population", "host": "d.example", "sha256": sha(img("plain")),
                    "geom": {"x": 1}, "aligned": False, "centred_level": True})
    records.append({"group": "population", "host": "e.example", "sha256": sha(img("noface")),
                    "n_faces": 0})
    records.append({"group": CTRL, "host": "we-news.example", "sha256": sha(img("ctrl")),
                    "geom": {"x": 1}, "aligned": True, "centred_level": True})
    records.append({"group": "documented:si-advon-2023", "host": "si.example",
                    "sha256": sha(img("doc")), "geom": {"x": 1}, "aligned": True,
                    "centred_level": True})
    with open(os.path.join(folder, "records.jsonl"), "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    summary = {"version": "0.2.0", "groups": {"population": {
        "sites": 900, "status": {"ok": 800}, "sites_with_single_face": 400,
        "unique_single_face_images": 1000, "unique_aligned": 4}}}
    with open(os.path.join(folder, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh)
    return records, flagged


def key_items(n_flags=2, n_each=12):
    items = []
    for i in range(n_flags):
        items.append({"item": "f%d" % i, "kind": "flag", "sha256": "f%063d" % i})
    for i in range(n_each):
        items.append({"item": "s%d" % i, "kind": "control_stylegan", "sha256": "a%063d" % i})
        items.append({"item": "r%d" % i, "kind": "control_ffhq", "sha256": "b%063d" % i})
    return items


def judge(items, stylegan_right, ffhq_right, flag="real"):
    out, s, r = {}, 0, 0
    for it in items:
        if it["kind"] == "flag":
            out[it["item"]] = flag
        elif it["kind"] == "control_stylegan":
            out[it["item"]] = "gan" if s < stylegan_right else "unsure"
            s += 1
        else:
            out[it["item"]] = "real" if r < ffhq_right else "gan"
            r += 1
    return out


class Helpers(unittest.TestCase):
    def test_group_key(self):
        self.assertEqual(rb.group_key("population"), "population")
        self.assertEqual(rb.group_key(CTRL), CTRL)
        self.assertEqual(rb.group_key("documented:si-advon-2023"), "documented:si-advon-2023")
        self.assertEqual(rb.group_key(""), "")

    def test_ext_of(self):
        self.assertEqual(rb.ext_of(JPEG + b"x"), "jpg")
        self.assertEqual(rb.ext_of(b"\x89PNG\r\n\x1a\nxyz"), "png")
        self.assertEqual(rb.ext_of(b"RIFF0000WEBPxx"), "webp")
        self.assertEqual(rb.ext_of(b"GIF89a..."), "gif")
        self.assertEqual(rb.ext_of(b"????"), "jpg")

    def test_select_flags(self):
        with tempfile.TemporaryDirectory(prefix="mv2-review-test-") as tmp:
            records, flagged = make_survey_out(tmp)
            got = rb.select_flags(records)
            self.assertEqual([r["sha256"] for r in got], [sha(d) for d in flagged])
            self.assertEqual(got[0]["author_page"], "p0")       # first record per picture
            self.assertTrue(rb.find_saved(tmp, got[0]).endswith(".jpg"))
            self.assertTrue(os.path.isfile(rb.find_saved(tmp, got[3])))   # no "saved" field
            self.assertIsNone(rb.find_saved(tmp, {"sha256": "0" * 64}))

    def test_pick_controls(self):
        rows = [(1, b"s1"), (0, b"r1"), (2, b"x"), (1, b"s2"), (1, b"s3"), (0, b"r2"),
                (None, b"y"), (0, b"r3"), (1, b"s4"), (0, b"r4"), (1, b"s5"), (0, b"r5")]
        got = rb.pick_controls(iter(rows), skip=2, take=2)
        self.assertEqual(got[1], [b"s3", b"s4"])
        self.assertEqual(got[0], [b"r3", b"r4"])
        short = rb.pick_controls(iter(rows[:6]), skip=2, take=2)
        self.assertEqual(short[1], [b"s3"])
        self.assertEqual(short[0], [])

    def test_pick_controls_defaults_come_after_the_calibration_images(self):
        got = rb.pick_controls(control_rows())
        self.assertEqual(len(got[0]), rb.N_CONTROLS)
        self.assertEqual(len(got[1]), rb.N_CONTROLS)
        self.assertEqual(got[1][0], img("ctl-1-300"))           # the 301st StyleGAN face
        self.assertEqual(got[0][-1], img("ctl-0-311"))          # the 312th real photo

    def test_blind_order(self):
        items = [{"sha256": "%064d" % i, "kind": "flag"} for i in range(35)]
        a = rb.blind_order([dict(it) for it in items])
        b = rb.blind_order([dict(it) for it in reversed(items)])
        self.assertEqual([it["sha256"] for it in a], [it["sha256"] for it in b])
        self.assertEqual([it["item"] for it in a][:2], ["item_01", "item_02"])
        self.assertEqual(a[-1]["item"], "item_35")
        self.assertEqual(sorted(it["sha256"] for it in a), [it["sha256"] for it in items])
        self.assertNotEqual([it["sha256"] for it in a], [it["sha256"] for it in items])
        c = rb.blind_order([dict(it) for it in items], seed=1)
        self.assertNotEqual([it["sha256"] for it in a], [it["sha256"] for it in c])
        with self.assertRaises(ValueError):
            rb.blind_order([{"sha256": "x"}, {"sha256": "x"}])


class Tally(unittest.TestCase):
    def test_gate_at_18_of_24(self):
        items = key_items()
        t = rb.tally(items, judge(items, 9, 9))
        self.assertEqual(t["gate"], {"controls": 24, "right": 18, "needed": 18, "passed": True})
        self.assertEqual(t["predictions"]["R1"]["verdict"], "false")
        self.assertEqual(t["by_kind"]["control_stylegan"],
                         {"n": 12, "gan": 9, "real": 0, "unsure": 3})
        self.assertEqual(t["by_kind"]["control_ffhq"], {"n": 12, "gan": 3, "real": 9, "unsure": 0})
        self.assertEqual(t["by_kind"]["flag"]["real"], 2)
        self.assertIsNone(t["detector"])
        self.assertEqual(t["predictions"]["R2"]["verdict"], "no_data")
        self.assertEqual(t["predictions"]["R3"]["verdict"], "no_data")

    def test_gate_fails_at_17_and_unsure_is_wrong(self):
        items = key_items()
        t = rb.tally(items, judge(items, 12, 5))
        self.assertEqual(t["gate"]["right"], 17)
        self.assertFalse(t["gate"]["passed"])
        self.assertEqual(t["predictions"]["R1"]["verdict"], "true")
        allunsure = {it["item"]: "unsure" for it in items}
        self.assertEqual(rb.tally(items, allunsure)["gate"]["right"], 0)

    def test_no_controls(self):
        items = key_items(n_flags=2, n_each=0)
        t = rb.tally(items, {"f0": "gan", "f1": "real"})
        self.assertFalse(t["gate"]["passed"])
        self.assertEqual(t["predictions"]["R1"]["verdict"], "no_data")

    def test_detector_predictions(self):
        items = key_items(n_flags=4)
        j = judge(items, 12, 12)
        j["f0"] = "gan"
        cf = {it["item"]: (0.9 if it["kind"] == "control_stylegan" else 0.1) for it in items}
        cf["s0"] = 0.2                                  # 11 of 12 StyleGAN controls flagged
        cf["r0"] = 0.5                                  # 1 of 12 FFHQ controls flagged
        cf["f0"] = 0.99
        t = rb.tally(items, j, cf)
        self.assertEqual(t["detector"]["control_stylegan"], {"n": 12, "scored": 12, "flagged": 11})
        self.assertEqual(t["detector"]["control_ffhq"], {"n": 12, "scored": 12, "flagged": 1})
        self.assertEqual(t["detector"]["flag"], {"n": 4, "scored": 4, "flagged": 1})
        self.assertEqual(t["predictions"]["R2"]["verdict"], "true")
        self.assertEqual(t["predictions"]["R3"]["verdict"], "true")
        self.assertEqual(t["flags_reviewer_and_detector"],
                         {"gan_and_detector_flag": 1, "real_and_no_detector_flag": 3})
        cf["s1"] = cf["s2"] = 0.0                       # 9 of 12: below 0.80
        self.assertEqual(rb.tally(items, j, cf)["predictions"]["R2"]["verdict"], "false")
        cf["s1"] = cf["s2"] = 0.9
        cf["r1"] = 0.7                                  # 2 of 12 FFHQ: above 0.10
        self.assertEqual(rb.tally(items, j, cf)["predictions"]["R2"]["verdict"], "false")
        for k in ("f0", "f1", "f2", "f3"):
            cf[k] = 0.8
        self.assertEqual(rb.tally(items, j, cf)["predictions"]["R3"]["verdict"], "false")
        cf["f3"] = None                                 # one flag not scored: nothing to grade
        self.assertEqual(rb.tally(items, j, cf)["predictions"]["R3"]["verdict"], "no_data")

    def test_judgments_must_be_complete_and_valid(self):
        items = key_items()
        j = judge(items, 12, 12)
        del j["f1"]
        with self.assertRaises(ValueError):
            rb.tally(items, j)
        with tempfile.TemporaryDirectory(prefix="mv2-review-test-") as tmp:
            path = os.path.join(tmp, "judgments.jsonl")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write('{"item": "item_01", "judgment": " GAN ", "notes": "x"}\n')
                fh.write('{"item": "item_02", "judgment": "real"}\n')
            self.assertEqual(rb.load_judgments(path), {"item_01": "gan", "item_02": "real"})
            with open(path, "a", encoding="utf-8") as fh:
                fh.write('{"item": "item_02", "judgment": "gan"}\n')
            with self.assertRaises(ValueError):
                rb.load_judgments(path)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write('{"item": "item_01", "judgment": "maybe"}\n')
            with self.assertRaises(ValueError):
                rb.load_judgments(path)


class StubDetector:
    name = "stub"

    def __init__(self, flagged):
        self.flagged = set(flagged)

    def prob(self, data):
        if data == img("ctl-0-305"):
            raise RuntimeError("cannot read")
        return 0.9 if data in self.flagged else 0.1


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="mv2-review-test-")
        self.addCleanup(self._tmp.cleanup)
        self.out = os.path.join(self._tmp.name, "survey1-out")
        self.work = os.path.join(self._tmp.name, "work")
        self.public = os.path.join(self._tmp.name, "public")
        self.records, self.flagged = make_survey_out(self.out)
        self.report = rb.build(self.out, "unused", self.work, to_png=fake_png,
                               control_rows=control_rows())
        with open(os.path.join(self.work, "key.json"), encoding="utf-8") as fh:
            self.key = json.load(fh)

    def write_judgments(self, flag_judgments, controls_right=True):
        by_sha = {sha(d): j for d, j in zip(self.flagged, flag_judgments)}
        path = os.path.join(self.work, "judgments.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for it in self.key["items"]:
                if it["kind"] == "flag":
                    j = by_sha[it["sha256"]]
                elif not controls_right:
                    j = "unsure"
                else:
                    j = "gan" if it["kind"] == "control_stylegan" else "real"
                fh.write(json.dumps({"item": it["item"], "judgment": j, "notes": ""}) + "\n")
        return path

    def stylegan_controls(self):
        return [img("ctl-1-%d" % i) for i in range(300, 312)]

    def test_build(self):
        self.assertEqual(self.report["flags_selected"], 4)
        self.assertEqual(self.report["flag_images_missing"], 0)
        self.assertEqual(self.report["controls_stylegan"], 12)
        self.assertEqual(self.report["controls_ffhq"], 12)
        self.assertEqual(self.report["items"], 28)
        self.assertEqual(self.report["not_converted"], 0)
        kinds = [it["kind"] for it in self.key["items"]]
        self.assertEqual(kinds.count("flag"), 4)
        self.assertEqual(kinds.count("control_stylegan"), 12)
        self.assertEqual(kinds.count("control_ffhq"), 12)
        self.assertEqual(self.key["seed"], rb.SEED)
        shown = sorted(os.listdir(os.path.join(self.work, "blind")))
        self.assertEqual(shown[0], "item_01.png")
        self.assertEqual(shown[-1], "judgments.template.jsonl")
        self.assertEqual(len(shown), 29)
        for it in self.key["items"]:                    # originals kept byte for byte
            with open(os.path.join(self.work, "orig", it["item"] + ".bin"), "rb") as fh:
                self.assertEqual(sha(fh.read()), it["sha256"])
        template = rb.load_jsonl(os.path.join(self.work, "blind", "judgments.template.jsonl"))
        self.assertEqual([t["item"] for t in template],
                         sorted(it["item"] for it in self.key["items"]))
        self.assertNotIn("kind", json.dumps(template))
        with self.assertRaises(SystemExit):             # built once
            rb.build(self.out, "unused", self.work, to_png=fake_png,
                     control_rows=control_rows())

    def test_pictures_that_cannot_be_converted_are_shown_as_they_are(self):
        work2 = os.path.join(self._tmp.name, "work2")

        def broken(_data):
            raise ValueError("no decoder")
        rep = rb.build(self.out, "unused", work2, to_png=broken, control_rows=control_rows())
        self.assertEqual(rep["not_converted"], 28)
        self.assertIn("item_01.jpg", os.listdir(os.path.join(work2, "blind")))

    def test_detector_waits_for_all_judgments(self):
        with self.assertRaises(FileNotFoundError):
            rb.run_detector(self.work, "unused", "unused", model=StubDetector([]))
        path = self.write_judgments(["gan", "gan", "real", "unsure"])
        lines = open(path, encoding="utf-8").read().splitlines()
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines[:-1]) + "\n")
        with self.assertRaises(ValueError):
            rb.run_detector(self.work, "unused", "unused", model=StubDetector([]))

    def test_review_applied_when_gate_passes(self):
        self.write_judgments(["gan", "gan", "real", "unsure"])     # both "gan" on a.example
        det = StubDetector(self.stylegan_controls() + [self.flagged[0], self.flagged[2]])
        rep = rb.run_detector(self.work, "unused", "unused", model=det)
        self.assertEqual(rep, {"items": 28, "scored": 27, "errors": 1})
        summary, grades = rb.score(self.work, self.out, self.public, reviewer="test-reviewer")
        self.assertTrue(summary["gate"]["passed"])
        self.assertEqual(summary["by_kind"]["flag"], {"n": 4, "gan": 2, "real": 1, "unsure": 1})
        self.assertEqual(summary["detector"]["control_ffhq"], {"n": 12, "scored": 11, "flagged": 0})
        self.assertEqual(summary["detector"]["flag"]["flagged"], 2)
        self.assertEqual(summary["predictions"]["R1"]["verdict"], "false")
        self.assertEqual(summary["predictions"]["R2"]["verdict"], "true")
        self.assertEqual(summary["predictions"]["R3"]["verdict"], "true")
        self.assertEqual(summary["flags_reviewer_and_detector"],
                         {"gan_and_detector_flag": 1, "gan_and_no_detector_flag": 1,
                          "real_and_detector_flag": 1, "unsure_and_no_detector_flag": 1})
        self.assertTrue(grades["review_applied"])
        b = grades["P5"]["reviewed_sites"]
        self.assertEqual((b["k"], b["n"]), (1, 400))               # one site, two pictures
        self.assertEqual(grades["P5"]["verdict"], "true")          # 1/400 < 0.01, 4/1000 < 0.02
        d = grades["sensitivity"]["P5_if_detector_flag_counted_as_gan"]["reviewed_sites"]
        self.assertEqual((d["k"], d["n"]), (2, 400))               # a.example and b.example
        self.assertEqual(grades["sensitivity"]["P5_if_review_counted_whatever_the_gate"],
                         grades["P5"])
        private = rb.load_jsonl(os.path.join(self.work, "review.jsonl"))
        self.assertEqual(len(private), 4)
        self.assertEqual(sum(1 for r in private if r["judged_gan"]), 2)
        for name in ("review_summary.json", "grades_survey1_review.json"):
            with open(os.path.join(self.public, name), encoding="utf-8") as fh:
                text = fh.read()
            self.assertIn("test-reviewer", text)
            for r in self.records:                                 # counts only
                self.assertNotIn(r["sha256"], text)
                self.assertNotIn(r["host"], text)

    def test_review_not_applied_when_gate_fails(self):
        self.write_judgments(["gan", "gan", "gan", "gan"], controls_right=False)
        summary, grades = rb.score(self.work, self.out, self.public)
        self.assertFalse(summary["gate"]["passed"])
        self.assertEqual(summary["predictions"]["R1"]["verdict"], "true")
        self.assertIsNone(summary["detector"])
        self.assertFalse(grades["review_applied"])
        self.assertEqual(grades["P5"]["verdict"], "pending_review")
        s = grades["sensitivity"]["P5_if_review_counted_whatever_the_gate"]
        self.assertEqual(s["reviewed_sites"]["k"], 3)              # a, b and c.example
        self.assertEqual(s["verdict"], "true")                     # 3/400 = 0.0075 < 0.01
        self.assertNotIn("P5_if_detector_flag_counted_as_gan", grades["sensitivity"])

    def test_changing_a_judgment_after_the_detector_step_voids_the_review(self):
        path = self.write_judgments(["real", "real", "real", "real"])
        rb.run_detector(self.work, "unused", "unused", model=StubDetector([]))
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("\n")
        with self.assertRaises(SystemExit):
            rb.score(self.work, self.out, self.public)

    def test_command_line_score(self):
        self.write_judgments(["real", "real", "real", "real"])
        rep = rb.main(["score", "--work", self.work, "--survey-out", self.out,
                       "--out", self.public, "--reviewer", "cli"])
        self.assertTrue(rep["review_applied"])
        self.assertEqual(rep["P5"]["reviewed_sites"]["k"], 0)
        self.assertEqual(rep["P5"]["verdict"], "true")
        self.assertEqual(rep["predictions"]["R1"], "false")


if __name__ == "__main__":
    unittest.main()
