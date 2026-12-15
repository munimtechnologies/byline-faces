#!/usr/bin/env python3
# Copyright 2026 Munim, Inc. (MV2). Licensed under the Apache License, Version 2.0 (Apache-2.0).
# Made with AI agents working for MV2 of Munim, Inc.
"""Blind review kit for survey 1's Test A flags. The rules are in REVIEW-1.md.

Published on 15 December 2026, before anyone had looked at a flagged headshot, so the way the
by-eye review is run and scored is fixed before its result is known.

Three steps, run in this order on the machine that holds survey 1's private output:

  build  Mixes the flagged population headshots with known StyleGAN faces and known real FFHQ
         photos (the controls), in an order fixed by a seed. Every picture is re-saved as a PNG
         with its longer side at 256 pixels, so file format and size do not give the group
         away. Writes WORK/blind/ (what the reviewer sees) and WORK/key.json (what the
         reviewer must not see).
  cf     After every item has a judgment in WORK/judgments.jsonl, scores the original image
         bytes with Community Forensics (commfor.py, as used in survey 2).
  score  Unblinds. Counts the reviewer's judgments on the controls and on the flags, applies
         the gate of REVIEW-1.md, and re-grades prediction P5 with the published grader
         (grade_surveys12.py). Writes counts only: no image hash and no site name.

Usage:
  python review_blind.py build --survey-out OUT --data-dir DATA --work WORK
  python review_blind.py cf    --work WORK --data-dir DATA --commfor-dir DIR_WITH_COMMFOR_PY
  python review_blind.py score --work WORK --survey-out OUT --out PUBLIC_DIR [--reviewer TEXT]

WORK/judgments.jsonl has one line per item: {"item": "item_01", "judgment": "gan" | "real" |
"unsure", "notes": "..."}. build and score need only the standard library, plus OpenCV for the
PNG step; cf needs what commfor.py needs.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys

__version__ = "0.6.1"

SEED = 20261215            # order of the items
N_CONTROLS = 12            # known StyleGAN faces, and the same number of real FFHQ photos
SKIP_CALIBRATION = 300     # survey 1 calibrated on the first 300 of each; controls come after
SIDE = 256                 # longer side of every picture shown to the reviewer, in pixels
JUDGMENTS = ("gan", "real", "unsure")
GATE_SHARE = 0.75          # share of controls the reviewer must get right (18 of 24)
CF_T = 0.5                 # Community Forensics threshold, as in survey 2
R2_MIN_STYLEGAN = 0.80     # R2: at least this share of StyleGAN controls flagged by the detector
R2_MAX_FFHQ = 0.10         # R2: at most this share of real FFHQ controls flagged
R3_MAX_FLAGS = 3           # R3: the detector flags at most this many of the flagged headshots
PARQUET = "hf140k-test-00000-of-00002.parquet"
WEIGHTS = "commfor-model-384.safetensors"
EPS = 1e-9


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)
        fh.write("\n")


def file_sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def group_key(group):
    """Same rule as byline_faces.group_key."""
    head = (group or "").split(":")[0]
    return group if head in ("control", "documented") else head


def ext_of(data, default="jpg"):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[:3] == b"\xff\xd8\xff":
        return "jpg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    return default


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def select_flags(records):
    """The population headshots survey 1 counted as 'unique_aligned': records of the
    population group with one face, first record per SHA-256, flagged by Test A. This is the
    rule of summarise() in job.py."""
    uniq = {}
    for r in records:
        if group_key(r.get("group", "")) == "population" and "geom" in r and r.get("sha256"):
            uniq.setdefault(r["sha256"], r)
    return [r for r in uniq.values() if r.get("aligned")]


def find_saved(survey_out, rec):
    """Path of the copy job.py kept of a flagged image, or None."""
    saved = rec.get("saved")
    if saved:
        path = os.path.join(survey_out, saved)
        if os.path.isfile(path):
            return path
    hits = sorted(glob.glob(os.path.join(survey_out, "flagged", "*", rec["sha256"][:16] + ".*")))
    return hits[0] if hits else None


def iter_parquet_faces(path):
    """(label, jpeg bytes) for each row of the 140k-Real-and-Fake-Faces shard, in file order
    (label 1 = StyleGAN, 0 = real FFHQ). Same reader as job.iter_parquet_faces."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    lab_col = "label" if "label" in names else "generator"
    for batch in pf.iter_batches(batch_size=64, columns=["image", lab_col]):
        imgs = batch.column(batch.schema.get_field_index("image"))
        labels = batch.column(batch.schema.get_field_index(lab_col)).to_pylist()
        for i, lab in enumerate(labels):
            cell = imgs[i].as_py()
            data = cell.get("bytes") if isinstance(cell, dict) else cell
            if isinstance(lab, str):
                lab = 1 if "fake" in lab.lower() or "gan" in lab.lower() else 0
            if data and lab is not None:
                yield int(lab), data


def pick_controls(rows, skip=SKIP_CALIBRATION, take=N_CONTROLS):
    """From (label, bytes) rows in file order: for each label, the `take` images that come
    after the first `skip` of that label. Returns {1: [bytes, ...], 0: [bytes, ...]}."""
    seen = {0: 0, 1: 0}
    out = {0: [], 1: []}
    for lab, data in rows:
        if lab not in (0, 1):
            continue
        seen[lab] += 1
        if seen[lab] > skip and len(out[lab]) < take:
            out[lab].append(data)
        if len(out[0]) >= take and len(out[1]) >= take:
            break
    return out


def blind_order(items, seed=SEED):
    """Sort by SHA-256, shuffle with the fixed seed, and name the items item_01, item_02, ...
    The result does not depend on the order the items came in."""
    hashes = [it["sha256"] for it in items]
    if len(set(hashes)) != len(hashes):
        raise ValueError("two items share a SHA-256")
    ordered = sorted(items, key=lambda it: it["sha256"])
    random.Random(seed).shuffle(ordered)
    width = max(2, len(str(len(ordered))))
    for i, it in enumerate(ordered, 1):
        it["item"] = "item_%0*d" % (width, i)
    return ordered


def png_fixed_side(data, side=SIDE):
    """The picture as PNG bytes with its longer side at `side` pixels."""
    import cv2
    import numpy
    im = cv2.imdecode(numpy.frombuffer(data, dtype=numpy.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("image could not be decoded")
    h, w = im.shape[:2]
    scale = side / float(max(h, w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    if (nw, nh) != (w, h):
        im = cv2.resize(im, (nw, nh),
                        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", im)
    if not ok:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()


def build(survey_out, data_dir, work, seed=SEED, controls=N_CONTROLS, skip=SKIP_CALIBRATION,
          to_png=None, control_rows=None):
    key_path = os.path.join(work, "key.json")
    if os.path.exists(key_path):
        raise SystemExit("%s exists: the review set is built once and never rebuilt" % key_path)
    blind_dir = os.path.join(work, "blind")
    orig_dir = os.path.join(work, "orig")
    os.makedirs(blind_dir, exist_ok=True)
    os.makedirs(orig_dir, exist_ok=True)

    flags = select_flags(load_jsonl(os.path.join(survey_out, "records.jsonl")))
    items, missing = [], 0
    for r in flags:
        path = find_saved(survey_out, r)
        if not path:
            missing += 1
            continue
        with open(path, "rb") as fh:
            items.append({"kind": "flag", "sha256": r["sha256"], "data": fh.read()})
    if control_rows is None:
        control_rows = iter_parquet_faces(os.path.join(data_dir, PARQUET))
    picked = pick_controls(control_rows, skip, controls)
    for label, kind in ((1, "control_stylegan"), (0, "control_ffhq")):
        for data in picked[label]:
            items.append({"kind": kind, "sha256": hashlib.sha256(data).hexdigest(),
                          "data": data})
    seen, unique = set(), []
    for it in items:
        if it["sha256"] not in seen:
            seen.add(it["sha256"])
            unique.append(it)

    convert = to_png or png_fixed_side
    key_items, not_converted = [], 0
    for it in blind_order(unique, seed):
        data = it["data"]
        with open(os.path.join(orig_dir, it["item"] + ".bin"), "wb") as fh:
            fh.write(data)
        try:
            shown, name, err = convert(data), it["item"] + ".png", None
        except Exception as e:  # shown as it is, and counted in the report
            shown, name = data, it["item"] + "." + ext_of(data)
            err = "%s: %s" % (type(e).__name__, str(e)[:120])
            not_converted += 1
        with open(os.path.join(blind_dir, name), "wb") as fh:
            fh.write(shown)
        key_items.append({"item": it["item"], "kind": it["kind"], "sha256": it["sha256"],
                          "file": name, "convert_error": err})
    write_json(key_path, {"protocol": "REVIEW-1.md", "kit": "review_blind.py " + __version__,
                          "seed": seed, "side": SIDE, "items": key_items})
    with open(os.path.join(blind_dir, "judgments.template.jsonl"), "w", encoding="utf-8") as fh:
        for it in sorted(key_items, key=lambda k: k["item"]):
            fh.write(json.dumps({"item": it["item"], "judgment": "", "notes": ""}) + "\n")
    return {"flags_selected": len(flags), "flag_images_missing": missing,
            "controls_stylegan": len(picked[1]), "controls_ffhq": len(picked[0]),
            "items": len(key_items), "not_converted": not_converted, "blind_dir": blind_dir}


# ---------------------------------------------------------------------------
# judgments, detector, score
# ---------------------------------------------------------------------------

def load_judgments(path):
    out = {}
    for r in load_jsonl(path):
        item = r.get("item")
        if not item:
            continue
        j = (r.get("judgment") or "").strip().lower()
        if j not in JUDGMENTS:
            raise ValueError("%s: judgment must be one of %s" % (item, ", ".join(JUDGMENTS)))
        if item in out:
            raise ValueError("%s is judged twice" % item)
        out[item] = j
    return out


def check_complete(key_items, judgments):
    missing = [it["item"] for it in key_items if it["item"] not in judgments]
    if missing:
        raise ValueError("no judgment for: " + ", ".join(missing))


def run_detector(work, data_dir, commfor_dir, model=None):
    """Community Forensics on the original bytes of every item. Refuses to run until every
    item has a judgment, and records the SHA-256 of judgments.jsonl so that score can tell
    if a judgment was changed afterwards."""
    key = load_json(os.path.join(work, "key.json"))
    jpath = os.path.join(work, "judgments.jsonl")
    check_complete(key["items"], load_judgments(jpath))
    if model is None:
        sys.path.insert(0, commfor_dir)
        import commfor
        model = commfor.CommFor(os.path.join(data_dir, WEIGHTS))
    scores, errors = {}, {}
    for it in key["items"]:
        with open(os.path.join(work, "orig", it["item"] + ".bin"), "rb") as fh:
            data = fh.read()
        try:
            scores[it["item"]] = model.prob(data)
        except Exception as e:
            scores[it["item"]] = None
            errors[it["item"]] = "%s: %s" % (type(e).__name__, str(e)[:120])
    write_json(os.path.join(work, "cf_scores.json"),
               {"model": getattr(model, "name", None), "threshold": CF_T,
                "judgments_sha256": file_sha256(jpath), "scores": scores, "errors": errors})
    return {"items": len(scores), "scored": sum(1 for v in scores.values() if v is not None),
            "errors": len(errors)}


def _verdict(cond):
    if cond is None:
        return "no_data"
    return "true" if cond else "false"


def tally(key_items, judgments, cf=None):
    """Counts only. `cf` maps item -> detector score (or None), or is None if not run."""
    check_complete(key_items, judgments)
    kinds = {}
    for it in key_items:
        k = kinds.setdefault(it["kind"], {"n": 0, "gan": 0, "real": 0, "unsure": 0})
        k["n"] += 1
        k[judgments[it["item"]]] += 1
    zero = {"n": 0, "gan": 0, "real": 0, "unsure": 0}
    sg = kinds.get("control_stylegan", zero)
    ff = kinds.get("control_ffhq", zero)
    n_ctrl = sg["n"] + ff["n"]
    right = sg["gan"] + ff["real"]
    needed = int(math.ceil(GATE_SHARE * n_ctrl - EPS))
    passed = bool(n_ctrl) and right >= needed
    gate = {"controls": n_ctrl, "right": right, "needed": needed, "passed": passed}

    detector, cross = None, None
    r2 = r3 = None
    if cf is not None:
        detector, cross = {}, {}
        for it in key_items:
            p = cf.get(it["item"])
            d = detector.setdefault(it["kind"], {"n": 0, "scored": 0, "flagged": 0})
            d["n"] += 1
            if p is None:
                continue
            d["scored"] += 1
            hit = p >= CF_T
            d["flagged"] += int(hit)
            if it["kind"] == "flag":
                cell = "%s_and_%s" % (judgments[it["item"]],
                                      "detector_flag" if hit else "no_detector_flag")
                cross[cell] = cross.get(cell, 0) + 1
        dsg = detector.get("control_stylegan") or {"scored": 0, "flagged": 0}
        dff = detector.get("control_ffhq") or {"scored": 0, "flagged": 0}
        if dsg["scored"] and dff["scored"]:
            r2 = (dsg["flagged"] >= R2_MIN_STYLEGAN * dsg["scored"] - EPS
                  and dff["flagged"] <= R2_MAX_FFHQ * dff["scored"] + EPS)
        dfl = detector.get("flag") or {"n": 0, "scored": 0, "flagged": 0}
        if dfl["scored"] and dfl["scored"] == dfl["n"]:
            r3 = dfl["flagged"] <= R3_MAX_FLAGS
    predictions = {
        "R1": {"verdict": _verdict((not passed) if n_ctrl else None),
               "needed": "the reviewer gets fewer than 75% of the controls right"},
        "R2": {"verdict": _verdict(r2),
               "needed": "detector flags >= 0.80 of StyleGAN controls and <= 0.10 of FFHQ controls"},
        "R3": {"verdict": _verdict(r3),
               "needed": "detector flags at most %d of the flagged headshots" % R3_MAX_FLAGS},
    }
    return {"items": len(key_items), "by_kind": kinds, "gate": gate, "detector": detector,
            "flags_reviewer_and_detector": cross, "predictions": predictions}


def score(work, survey_out, out_dir, reviewer=""):
    key = load_json(os.path.join(work, "key.json"))
    jpath = os.path.join(work, "judgments.jsonl")
    judgments = load_judgments(jpath)
    cf_scores, cf_model = None, None
    cf_path = os.path.join(work, "cf_scores.json")
    if os.path.exists(cf_path):
        c = load_json(cf_path)
        if c.get("judgments_sha256") != file_sha256(jpath):
            raise SystemExit("judgments.jsonl changed after the detector step: the review is void")
        cf_scores, cf_model = c.get("scores") or {}, c.get("model")
    summary = tally(key["items"], judgments, cf_scores)

    flags = [it for it in key["items"] if it["kind"] == "flag"]
    review = {it["sha256"]: judgments[it["item"]] == "gan" for it in flags}
    with open(os.path.join(work, "review.jsonl"), "w", encoding="utf-8") as fh:   # private
        for it in flags:
            fh.write(json.dumps({"sha256": it["sha256"],
                                 "judged_gan": review[it["sha256"]]}) + "\n")

    import grade_surveys12 as grader
    survey_summary = load_json(os.path.join(survey_out, "summary.json"))
    records = load_jsonl(os.path.join(survey_out, "records.jsonl"))

    def p5(rev):
        return grader.grade_survey1({}, {}, survey_summary, None, records,
                                    rev)["predictions"]["P5"]

    applied = review if summary["gate"]["passed"] else None
    sensitivity = {"P5_if_review_counted_whatever_the_gate": p5(review)}
    if cf_scores is not None:
        by_detector = {it["sha256"]: (cf_scores.get(it["item"]) is not None
                                      and cf_scores[it["item"]] >= CF_T) for it in flags}
        sensitivity["P5_if_detector_flag_counted_as_gan"] = p5(by_detector)
    head = {"protocol": "REVIEW-1.md", "kit": "review_blind.py " + __version__,
            "reviewer": reviewer, "detector_model": cf_model, "seed": key.get("seed")}
    grades = dict(head, grader="grade_surveys12.py " + grader.__version__,
                  review_applied=applied is not None, P5=p5(applied), sensitivity=sensitivity)
    summary = dict(head, **summary)
    os.makedirs(out_dir, exist_ok=True)
    write_json(os.path.join(out_dir, "review_summary.json"), summary)
    write_json(os.path.join(out_dir, "grades_survey1_review.json"), grades)
    return summary, grades


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--survey-out", required=True)
    b.add_argument("--data-dir", required=True)
    b.add_argument("--work", required=True)
    d = sub.add_parser("cf")
    d.add_argument("--work", required=True)
    d.add_argument("--data-dir", required=True)
    d.add_argument("--commfor-dir", required=True)
    s = sub.add_parser("score")
    s.add_argument("--work", required=True)
    s.add_argument("--survey-out", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--reviewer", default="")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        report = build(args.survey_out, args.data_dir, args.work)
    elif args.cmd == "cf":
        report = run_detector(args.work, args.data_dir, args.commfor_dir)
    else:
        summary, grades = score(args.work, args.survey_out, args.out, args.reviewer)
        report = {"gate": summary["gate"], "by_kind": summary["by_kind"],
                  "detector": summary["detector"],
                  "flags_reviewer_and_detector": summary["flags_reviewer_and_detector"],
                  "predictions": {k: v["verdict"] for k, v in summary["predictions"].items()},
                  "review_applied": grades["review_applied"], "P5": grades["P5"],
                  "sensitivity": grades["sensitivity"]}
    sys.stdout.write(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    main()
