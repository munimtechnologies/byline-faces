# Copyright 2026 Munim, Inc. (MV2). Licensed under the Apache License, Version 2.0 (Apache-2.0).
# Made with AI agents working for MV2 of Munim, Inc.
"""Standard-library tests for bench6.py (survey 6, stage A). No network, no torch."""
import io
import math
import unittest

import bench6 as b


def summary_for(rate_by_set, n=100, auc_by_set=None):
    """A detector summary with the given recall per modern/older set (synthetic scores)."""
    per = {s: [0.0] * 300 for s in b.REAL}
    for s, r in rate_by_set.items():
        k = int(round(r * n))
        per[s] = [1.0] * k + [0.0] * (n - k)
    return b.summarise_detector(per)


class Stats(unittest.TestCase):
    def test_threshold_flags_at_most_one_percent(self):
        real = [i / 1000.0 for i in range(900)]
        t = b.threshold_at_fpr(real)
        flagged = sum(1 for x in real if x > t)
        self.assertEqual(flagged, 9)
        self.assertAlmostEqual(t, 0.890)

    def test_threshold_small_and_ties(self):
        self.assertIsNone(b.threshold_at_fpr([]))
        self.assertEqual(b.threshold_at_fpr([0.5] * 50), 0.5)
        self.assertEqual(b.flagged_rate([0.5, 0.6], 0.5), 0.5)
        self.assertEqual(b.threshold_at_fpr([0.1, None, float("nan"), 0.2]), 0.2)

    def test_auc(self):
        self.assertEqual(b.auc([1, 2, 3], [0, 0]), 1.0)
        self.assertEqual(b.auc([0], [1]), 0.0)
        self.assertEqual(b.auc([1, 1], [1, 1]), 0.5)
        self.assertAlmostEqual(b.auc([0.2, 0.8], [0.5]), 0.5)
        self.assertIsNone(b.auc([], [1]))

    def test_wilson(self):
        lo, hi = b.wilson(0, 475)
        self.assertAlmostEqual(lo, 0.0, places=12)
        self.assertAlmostEqual(hi, 0.00802, places=4)
        lo, hi = b.wilson(11, 1487)
        self.assertAlmostEqual(lo, 0.0041, places=4)
        self.assertAlmostEqual(hi, 0.0132, places=4)
        self.assertIsNone(b.wilson(0, 0))


class Sampling(unittest.TestCase):
    def test_spread_pick(self):
        self.assertEqual(b.spread_pick(list(range(10)), 5), [0, 2, 4, 6, 8])
        self.assertEqual(b.spread_pick([1, 2], 5), [1, 2])
        self.assertEqual(b.spread_pick([], 3), [])

    def test_sfhq_groups_by_prefix(self):
        names = ["images/FLUX1_dev_image_0000002.jpg", "images/FLUX1_dev_image_0000001.jpg",
                 "images/FLUX1_pro_image_0000001.jpg", "images/FLUX1_schnell_image_0000009.jpg",
                 "images/SDXL_image_0000001.jpg", "images/DALLE3_image_0000001.jpg",
                 "SFHQ_T2I_dataset.csv", "__MACOSX/images/._SDXL_image_0000001.jpg",
                 "images/other.jpg"]
        g = b.sfhq_groups(names)
        self.assertEqual(sorted(g), ["dalle3", "flux1_dev", "flux1_pro", "flux1_schnell", "sdxl"])
        self.assertEqual(g["flux1_dev"], ["images/FLUX1_dev_image_0000001.jpg",
                                          "images/FLUX1_dev_image_0000002.jpg"])
        self.assertEqual(len(g["sdxl"]), 1)

    def test_sfhq_groups_by_csv(self):
        csv_text = ("image_filename,model_used,text_prompt,configs\n"
                    "img_1.jpg,FLUX1_pro,\"a, b\",{}\nimg_2.jpg,SDXL,c,{}\nimg_3.jpg,OTHER,d,{}\n")
        m = b.parse_sfhq_csv(csv_text)
        g = b.sfhq_groups(["x/img_1.jpg", "x/img_2.jpg", "x/img_3.jpg"], m)
        self.assertEqual(g, {"flux1_pro": ["x/img_1.jpg"], "sdxl": ["x/img_2.jpg"]})

    def test_dedupe(self):
        out = b.dedupe([("a", b"1"), ("b", b"2"), ("c", b"1")])
        self.assertEqual([n for n, _ in out], ["a", "b"])


class Selection(unittest.TestCase):
    def setUp(self):
        modern_hi = {s: 0.8 for s in b.MODERN}
        modern_hi.update(sd15=0.9, stylegan=1.0)
        modern_lo = {s: 0.2 for s in b.MODERN}
        modern_lo.update(sd15=0.5, stylegan=0.9, flux2_klein=0.95)
        self.by_det = {
            "commfor": {"news": summary_for(modern_lo), "clean": summary_for(modern_lo)},
            "univfd": {"news": summary_for(modern_hi),
                       "clean": summary_for({s: 0.9 for s in b.MODERN + b.OLDER})},
        }

    def test_summary_threshold_and_recall(self):
        s = self.by_det["univfd"]["news"]
        self.assertEqual(s["n_real"], 900)
        self.assertEqual(s["real_flagged"], 0)
        self.assertAlmostEqual(s["mean_modern_recall"], 0.8)
        self.assertEqual(len(s["modern_sets"]), 6)
        self.assertAlmostEqual(s["sets"]["sdxl"]["auc"], 0.9)

    def test_winner(self):
        sel = b.select_winner(self.by_det)
        self.assertEqual(sel["winner"], "univfd")
        self.assertTrue(sel["usable"])
        self.assertEqual([r["detector"] for r in sel["ranking"]], ["univfd", "commfor"])

    def test_insufficient(self):
        few = {"x": {"news": summary_for({"sdxl": 0.9, "dalle3": 0.9, "sd15": 0.5})}}
        sel = b.select_winner(few)
        self.assertIsNone(sel["winner"])
        self.assertEqual(sel["status"], "insufficient")

    def test_small_set_does_not_count(self):
        s = summary_for({"sdxl": 0.5}, n=20)
        self.assertFalse(s["sets"]["sdxl"]["counts"])
        self.assertEqual(s["modern_sets"], [])

    def test_grades(self):
        sel = b.select_winner(self.by_det)
        g = b.grade(self.by_det, sel)
        self.assertEqual(g["B1"]["verdict"], "true")      # 0.8 < 0.9
        self.assertEqual(g["B2"]["verdict"], "true")      # 0.8 >= 0.5
        self.assertEqual(g["B3"]["verdict"], "true")      # commfor (0.2*5+0.95)/6 < 0.5
        self.assertEqual(g["B4"]["verdict"], "true")      # 0.8 < 0.9
        self.assertEqual(g["B5"]["verdict"], "true")      # flux2_klein best = commfor
        self.assertEqual(g["B5"]["best_by_set"]["flux2_klein"], "commfor")
        # B6: commfor FLUX mean (0.2*3 + 0.95)/4 = 0.3875 < 0.5; univfd 0.8 < 0.9 -> true
        self.assertEqual(g["B6"]["verdict"], "true")
        self.assertAlmostEqual(g["B6"]["flux_vs_sd15"]["commfor"]["flux"], 0.3875)
        self.assertEqual(g["B6"]["flux_vs_sd15"]["univfd"]["sd15"], 0.9)

    def test_b6_false_when_one_detector_better_on_flux(self):
        rates = {s: 0.9 for s in b.MODERN}
        rates.update(sd15=0.5, stylegan=0.9)
        by_det = dict(self.by_det)
        by_det["organika"] = {"news": summary_for(rates)}
        g = b.grade(by_det, b.select_winner(by_det))
        self.assertEqual(g["B6"]["verdict"], "false")
        self.assertEqual(g["B1"]["verdict"], "false")     # 0.9 is not below 0.9

    def test_grades_no_data(self):
        g = b.grade({}, {"winner": None})
        self.assertTrue(all(v["verdict"] == "no_data" for v in g.values()))


class Prereg(unittest.TestCase):
    def test_wait_for_prereg(self):
        calls = []

        def get(url, timeout=60):
            calls.append(url)
            if url == b.PREREG_URL:
                return 200, url, b"# Survey 6: pre-registration"
            return 404, url, b""
        rec = b.wait_for_prereg(1, log=lambda *a: None, sleep=lambda s: None, get=get)
        self.assertTrue(rec["public"])
        self.assertEqual(len(rec["prereg_sha256"]), 64)
        self.assertFalse(rec["code_matches_github"])
        self.assertEqual(calls, [b.PREREG_URL, b.CODE_URL])


class NewsVariant(unittest.TestCase):
    def test_news_variant(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        buf = io.BytesIO()
        Image.new("RGB", (1024, 768), (120, 80, 40)).save(buf, "PNG")
        out = b.news_variant(buf.getvalue())
        im = Image.open(io.BytesIO(out))
        self.assertEqual(im.format, "JPEG")
        self.assertEqual(im.size, (341, 256))
        buf = io.BytesIO()
        Image.new("RGB", (200, 300)).save(buf, "PNG")
        self.assertEqual(Image.open(io.BytesIO(b.news_variant(buf.getvalue()))).size, (200, 300))


if __name__ == "__main__":
    unittest.main()
