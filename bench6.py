#!/usr/bin/env python3
# Copyright 2026 Munim, Inc. (MV2). Licensed under the Apache License, Version 2.0 (Apache-2.0).
# Made with AI agents working for MV2 of Munim, Inc.
"""Survey 6, stage A (PREREGISTRATION-6.md): which open AI-image detector sees today's
AI-made faces at a 1% false-alarm rate on real photos?

Four candidate detectors score up to 100 faces from each of eight AI-made sets and up to 300
faces from each of three real sets, as published ("clean") and after news-style resizing and
JPEG compression ("news"). For each detector the threshold flags at most 1% of the pooled real
faces. The winner is picked by the rule in PREREGISTRATION-6.md and predictions B1-B6 are
graded by grade().

The statistics, sampling, grouping and grading are standard-library code (tested in
test_bench6.py without a network). Fetching and scoring need torch, timm, safetensors,
open_clip, transformers, pyarrow, numpy and Pillow, imported only when used.

    python bench6.py --out-dir out --data-dir data --time-budget-min 280
"""
import argparse
import gc
import hashlib
import io
import json
import math
import os
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile

VERSION = "0.8.0"
USER_AGENT = ("byline-faces/0.8 (+https://github.com/munimtechnologies/byline-faces; "
              "mv2@munimtech.com)")
RAW = "https://raw.githubusercontent.com/munimtechnologies/byline-faces/main/"
PREREG_URL = RAW + "PREREGISTRATION-6.md"
CODE_URL = RAW + "bench6.py"

FPR = 0.01
USABLE_RECALL = 0.50
B1_CEILING = 0.90
MIN_SET = 30
MIN_MODERN_SETS = 4
N_POS = 100
N_REAL = 300
NEWS_SIDE = 256
NEWS_QUALITY = 80
CONDITIONS = ("news", "clean")
PRIMARY = "news"

MODERN = ("flux1_pro", "flux1_dev", "flux1_schnell", "flux2_klein", "sdxl", "dalle3")
FLUX = ("flux1_pro", "flux1_dev", "flux1_schnell", "flux2_klein")
OLDER = ("sd15", "stylegan")
REAL = ("ffhq", "imdbwiki", "lfw")
DETECTORS = ("commfor", "organika", "haywoodsloan", "univfd")

HF = "https://huggingface.co/datasets/"
SFHQ_ZIP = HF + "bitmind/SyntheticFacesHighQuality-T2I/resolve/main/SyntheticFacesHighQuality.zip"
SFHQ_SMALL = HF + "bitmind/SyntheticFacesHighQuality-T2I/resolve/main/small-sample.zip"
SFHQ_PREFIX = {"FLUX1_pro_image_": "flux1_pro", "FLUX1_dev_image_": "flux1_dev",
               "FLUX1_schnell_image_": "flux1_schnell", "SDXL_image_": "sdxl",
               "DALLE3_image_": "dalle3"}
SFHQ_MODEL = {"FLUX1_pro": "flux1_pro", "FLUX1_dev": "flux1_dev",
              "FLUX1_schnell": "flux1_schnell", "SDXL": "sdxl", "DALLE3": "dalle3"}
FLUX2_PARQUET = ("https://huggingface.co/api/datasets/agentlans/FLUX.2-klein-4B-faces/"
                 "parquet/default/train/0.parquet")
HF140K = HF + "TheKernel01/140k-Real-and-Fake-Faces/resolve/main/data/test-00000-of-00002.parquet"
HF140K_SIZE = 287361642
DFF_BASE = HF + "OpenRL/DeepFakeFace/resolve/main/"
LFW_URLS = ["https://ndownloader.figshare.com/files/5976018",
            "http://vis-www.cs.umass.edu/lfw/lfw.tgz"]

UNIVFD_FC = ("https://github.com/WisconsinAIVision/UniversalFakeDetect/raw/main/"
             "pretrained_weights/fc_weights.pth")
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
HF_MODELS = {"organika": "Organika/sdxl-detector",
             "haywoodsloan": "haywoodsloan/ai-image-detector-deploy"}
FAKE_LABELS = ("artificial", "fake", "ai", "ai-generated", "generated")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp")


# ---------------------------------------------------------------------------
# Statistics (standard library)
# ---------------------------------------------------------------------------

def clean_scores(scores):
    return [float(s) for s in scores if s is not None and math.isfinite(float(s))]


def threshold_at_fpr(real, fpr=FPR):
    """t such that 'score > t' flags at most floor(fpr * n) real scores."""
    r = sorted(clean_scores(real), reverse=True)
    if not r:
        return None
    k = int(math.floor(fpr * len(r) + 1e-9))
    return r[min(k, len(r) - 1)]


def flagged_rate(scores, t):
    s = clean_scores(scores)
    if not s or t is None:
        return None
    return sum(1 for x in s if x > t) / len(s)


def auc(pos, neg):
    """P(score of a positive > score of a negative), ties count half."""
    p, n = clean_scores(pos), clean_scores(neg)
    if not p or not n:
        return None
    allv = sorted([(v, 1) for v in p] + [(v, 0) for v in n])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        rank_sum += avg * sum(1 for q in range(i, j + 1) if allv[q][1] == 1)
        i = j + 1
    return (rank_sum - len(p) * (len(p) + 1) / 2.0) / (len(p) * len(n))


def wilson(k, n, z=1.959964):
    if not n:
        return None
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ---------------------------------------------------------------------------
# Sampling and grouping (standard library)
# ---------------------------------------------------------------------------

def spread_pick(items, n):
    """n items evenly spread over a list (deterministic)."""
    if n <= 0 or not items:
        return []
    k = min(n, len(items))
    return [items[i * len(items) // k] for i in range(k)]


def is_image_name(name):
    low = name.lower()
    return low.endswith(IMAGE_EXT) and "__macosx" not in low and not low.rsplit("/", 1)[-1].startswith(".")


def sfhq_groups(names, csv_map=None):
    """Split SFHQ-T2I member names into sets by their file-name prefix
    (e.g. 'FLUX1_dev_image_0000001.jpg'), else by the CSV's model_used column."""
    out = {}
    for name in sorted(names):
        if not is_image_name(name):
            continue
        base = name.replace("\\", "/").rsplit("/", 1)[-1]
        key = None
        for prefix, k in SFHQ_PREFIX.items():
            if base.startswith(prefix):
                key = k
                break
        if key is None and csv_map:
            key = SFHQ_MODEL.get(csv_map.get(base, ""))
        if key:
            out.setdefault(key, []).append(name)
    return out


def parse_sfhq_csv(text):
    """{image_filename: model_used} from SFHQ_T2I_dataset.csv."""
    import csv
    out = {}
    for row in csv.DictReader(io.StringIO(text)):
        fn, model = row.get("image_filename"), row.get("model_used")
        if fn and model:
            out[fn.replace("\\", "/").rsplit("/", 1)[-1]] = model
    return out


def dedupe(items):
    """[(name, bytes)] with exact duplicates (same SHA-256) dropped, order kept."""
    seen, out = set(), []
    for name, data in items:
        h = hashlib.sha256(data).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append((name, data))
    return out


# ---------------------------------------------------------------------------
# Summaries, selection and grading (standard library)
# ---------------------------------------------------------------------------

def summarise_detector(scores_by_set, fpr=FPR):
    """scores_by_set: {set: [score or None]} for one detector and condition."""
    real = []
    for s in REAL:
        real += clean_scores(scores_by_set.get(s, []))
    t = threshold_at_fpr(real, fpr)
    sets = {}
    for s in MODERN + OLDER + REAL:
        raw = scores_by_set.get(s)
        if raw is None:
            continue
        sc = clean_scores(raw)
        k = sum(1 for x in sc if x > t) if t is not None else None
        row = {"n": len(sc), "errors": len(raw) - len(sc), "flagged": k,
               "rate": (k / len(sc)) if (sc and k is not None) else None,
               "wilson95": wilson(k, len(sc)) if (sc and k is not None) else None}
        if s not in REAL:
            row["auc"] = auc(sc, real)
            row["counts"] = len(sc) >= MIN_SET
        sets[s] = row
    modern = [s for s in MODERN if s in sets and sets[s]["counts"]]
    flux = [s for s in FLUX if s in sets and sets[s]["counts"]]
    return {"threshold": t, "n_real": len(real),
            "real_flagged": sum(1 for x in real if t is not None and x > t),
            "sets": sets, "modern_sets": modern,
            "mean_modern_recall": mean([sets[s]["rate"] for s in modern]),
            "mean_modern_auc": mean([sets[s]["auc"] for s in modern]),
            "mean_flux_recall": mean([sets[s]["rate"] for s in flux]),
            "sd15_recall": sets["sd15"]["rate"] if "sd15" in sets and sets["sd15"]["counts"] else None}


def select_winner(by_det, condition=PRIMARY):
    """by_det: {detector: {condition: summary}}. Returns the selection record."""
    rows = []
    for d, conds in by_det.items():
        s = conds.get(condition)
        if not s or s.get("mean_modern_recall") is None:
            continue
        if len(s["modern_sets"]) < MIN_MODERN_SETS:
            continue
        rows.append((s["mean_modern_recall"], s["mean_modern_auc"] or 0.0, d))
    if not rows:
        return {"winner": None, "status": "insufficient", "usable": False, "ranking": []}
    rows.sort(key=lambda r: (-r[0], -r[1], r[2]))
    best = rows[0]
    return {"winner": best[2], "status": "ok", "usable": best[0] >= USABLE_RECALL,
            "winner_mean_modern_recall": best[0],
            "ranking": [{"detector": d, "mean_modern_recall": r, "mean_modern_auc": a}
                        for r, a, d in rows]}


def per_set_best(by_det, condition=PRIMARY):
    """{modern set: best detector by recall, ties by AUC, then name}."""
    out = {}
    for s in MODERN:
        cands = []
        for d, conds in by_det.items():
            row = (conds.get(condition) or {}).get("sets", {}).get(s)
            if row and row.get("counts") and row.get("rate") is not None:
                cands.append((-row["rate"], -(row.get("auc") or 0.0), d))
        if cands:
            out[s] = sorted(cands)[0][2]
    return out


def verdict(cond):
    return "no_data" if cond is None else ("true" if cond else "false")


def grade(by_det, selection):
    """Predictions B1-B6 of PREREGISTRATION-6.md."""
    prim = {d: c.get(PRIMARY) for d, c in by_det.items() if c.get(PRIMARY)}
    recalls = [s["mean_modern_recall"] for s in prim.values()
               if s.get("mean_modern_recall") is not None
               and len(s.get("modern_sets", [])) >= MIN_MODERN_SETS]
    g = {}
    g["B1"] = {"verdict": verdict(max(recalls) < B1_CEILING if recalls else None),
               "max_mean_modern_recall": max(recalls) if recalls else None}
    g["B2"] = {"verdict": verdict(max(recalls) >= USABLE_RECALL if recalls else None),
               "max_mean_modern_recall": max(recalls) if recalls else None}
    cf = prim.get("commfor")
    cfr = cf.get("mean_modern_recall") if cf and len(cf.get("modern_sets", [])) >= MIN_MODERN_SETS else None
    g["B3"] = {"verdict": verdict(cfr < USABLE_RECALL if cfr is not None else None),
               "commfor_mean_modern_recall": cfr}
    w = selection.get("winner")
    wn = (by_det.get(w) or {}).get("news") if w else None
    wc = (by_det.get(w) or {}).get("clean") if w else None
    a = wn.get("mean_modern_recall") if wn else None
    b = wc.get("mean_modern_recall") if wc else None
    g["B4"] = {"verdict": verdict(a < b if (a is not None and b is not None) else None),
               "winner": w, "news": a, "clean": b}
    best = per_set_best(by_det)
    g["B5"] = {"verdict": verdict(len(set(best.values())) >= 2 if len(best) >= 2 else None),
               "best_by_set": best}
    pairs = {d: (s.get("mean_flux_recall"), s.get("sd15_recall")) for d, s in prim.items()}
    ok = [f < sd for f, sd in pairs.values() if f is not None and sd is not None]
    complete = len(ok) == len(pairs) and len(pairs) > 0
    g["B6"] = {"verdict": verdict(all(ok) if complete else None),
               "flux_vs_sd15": {d: {"flux": f, "sd15": sd} for d, (f, sd) in pairs.items()}}
    return g


# ---------------------------------------------------------------------------
# Network helpers
# ---------------------------------------------------------------------------

def http_get(url, timeout=120, max_bytes=None):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.geturl(), r.read() if max_bytes is None else r.read(max_bytes)


def download(url, path, expect_size=None, timeout=300, log=print):
    if os.path.exists(path) and (expect_size is None or os.path.getsize(path) == expect_size):
        return True
    tmp = path + ".part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as fh:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
        if expect_size is not None and os.path.getsize(tmp) != expect_size:
            log("download size mismatch", url, os.path.getsize(tmp), expect_size)
            return False
        os.replace(tmp, path)
        return True
    except Exception as e:
        log("download failed", url, type(e).__name__, str(e)[:160])
        return False


def http_range_get(url, start, end, timeout=120, tries=6, sleep=time.sleep):
    """Bytes start..end (inclusive) and the total size; waits and retries on 429 and 5xx."""
    for attempt in range(tries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                   "Range": "bytes=%d-%d" % (start, end)})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if r.status != 206:
                    raise IOError("server ignored the Range header (status %s)" % r.status)
                cr = r.headers.get("Content-Range", "")
                data = r.read(end - start + 1)
            tail = cr.rsplit("/", 1)[-1] if "/" in cr else ""
            return data, (int(tail) if tail.isdigit() else None)
        except urllib.error.HTTPError as e:
            if (e.code == 429 or e.code >= 500) and attempt + 1 < tries:
                sleep(30 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt + 1 < tries:
                sleep(10 * (attempt + 1))
                continue
            raise


class RangeFile:
    """A read-only, seekable view of a remote file, enough for zipfile.ZipFile."""

    def __init__(self, url, getter=None, block=1 << 18):
        self.url, self.getter, self.block = url, getter or http_range_get, block
        self.pos, self.cache = 0, {}
        _d, total = self.getter(url, 0, 0)
        if not total:
            raise IOError("no total size in Content-Range")
        self.size, self.requests = total, 1

    def _block(self, i):
        if i not in self.cache:
            if len(self.cache) >= 32:
                self.cache.clear()
            start = i * self.block
            self.cache[i] = self.getter(self.url, start, min(self.size, start + self.block) - 1)[0]
            self.requests += 1
        return self.cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n > 4 * self.block:
            data = self.getter(self.url, self.pos, self.pos + n - 1)[0]
            self.requests += 1
            self.pos += len(data)
            return bytes(data)
        out = bytearray()
        while n > 0:
            i, off = divmod(self.pos, self.block)
            chunk = self._block(i)[off:off + n]
            if not chunk:
                break
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        self.pos = max(0, self.pos)
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True

    def close(self):
        self.cache.clear()


def wait_for_prereg(wait_min, log=print, sleep=time.sleep, get=http_get):
    """Block until PREREGISTRATION-6.md is public; record its hash and whether the published
    bench6.py equals this file."""
    rec = {"prereg_url": PREREG_URL, "waited_s": 0, "public": False}
    t0 = time.time()
    while True:
        try:
            st, _u, body = get(PREREG_URL, timeout=60)
            if st == 200 and b"Survey 6" in body:
                rec.update(public=True, prereg_sha256=hashlib.sha256(body).hexdigest())
                break
        except Exception as e:
            rec["last_error"] = "%s: %s" % (type(e).__name__, str(e)[:120])
        if time.time() - t0 > wait_min * 60:
            break
        sleep(120)
    rec["waited_s"] = round(time.time() - t0)
    try:
        st, _u, body = get(CODE_URL, timeout=60)
        with open(os.path.abspath(__file__), "rb") as fh:
            mine = fh.read()
        rec["code_sha256_running"] = hashlib.sha256(mine).hexdigest()
        rec["code_sha256_github"] = hashlib.sha256(body).hexdigest() if st == 200 else None
        rec["code_matches_github"] = st == 200 and body == mine
    except Exception as e:
        rec["code_check_error"] = "%s: %s" % (type(e).__name__, str(e)[:120])
    log("prereg", json.dumps(rec))
    return rec


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def parquet_rows(path, label_cols=()):
    """(label or None, image bytes) for each row of a Hugging Face image parquet file;
    the label comes from the first of label_cols that the file has."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    have = [c for c in label_cols if c in names]
    cols = ["image"] + have[:1]
    for batch in pf.iter_batches(batch_size=64, columns=cols):
        imgs = batch.column(0).to_pylist()
        labs = batch.column(1).to_pylist() if len(cols) > 1 else [None] * len(imgs)
        for cell, lab in zip(imgs, labs):
            data = cell.get("bytes") if isinstance(cell, dict) else cell
            if data:
                yield lab, data


def group_zip(zf, info):
    names = [i.filename for i in zf.infolist() if not i.is_dir()]
    groups = sfhq_groups(names)
    if not groups:
        csvs = [x for x in names if x.lower().endswith("sfhq_t2i_dataset.csv")]
        if csvs:
            groups = sfhq_groups(names, parse_sfhq_csv(zf.read(csvs[0]).decode("utf-8", "replace")))
            info["grouped_by"] = "csv"
    return names, groups


def collect_sfhq(n, log):
    info = {"source": SFHQ_ZIP}
    zf, names, groups = None, [], {}
    try:
        zf = zipfile.ZipFile(RangeFile(SFHQ_ZIP))
        names, groups = group_zip(zf, info)
        if not groups:
            raise IOError("no SFHQ-T2I model groups among %d members" % len(names))
    except Exception as e:
        info["range_error"] = "%s: %s" % (type(e).__name__, str(e)[:160])
        info["examples_big"] = names[:3]
        log("sfhq big zip not usable, using small-sample.zip", info["range_error"])
        info["source"] = SFHQ_SMALL
        tmp = os.path.join(ARGS.data_dir, "sfhq-small-sample.zip")
        if not download(SFHQ_SMALL, tmp, log=log):
            info["error"] = "small-sample download failed"
            return {}, info
        zf = zipfile.ZipFile(tmp)
        names, groups = group_zip(zf, info)
    info["members"] = len(names)
    info["group_sizes"] = {k: len(v) for k, v in groups.items()}
    info["examples"] = names[:3]
    out = {}
    for key, members in groups.items():
        got = []
        for name in spread_pick(members, n):
            try:
                got.append((name, zf.read(name)))
            except Exception as e:
                log("sfhq read", name, type(e).__name__)
        out[key] = dedupe(got)
    log("sfhq", json.dumps(info))
    return out, info


def collect_zip(url, n, log):
    rf = RangeFile(url)
    zf = zipfile.ZipFile(rf)
    names = sorted(i.filename for i in zf.infolist() if not i.is_dir() and is_image_name(i.filename))
    got = [(nm, zf.read(nm)) for nm in spread_pick(names, n)]
    return dedupe(got), {"source": url, "members": len(names), "range_requests": rf.requests}


def collect_all(args, log, deadline):
    sets, info = {}, {}
    try:
        sf, info["sfhq"] = collect_sfhq(args.n_pos, log)
        sets.update(sf)
    except Exception as e:
        info["sfhq"] = {"error": "%s: %s" % (type(e).__name__, str(e)[:160])}
    try:
        path = os.path.join(args.data_dir, "flux2-klein-0.parquet")
        if download(FLUX2_PARQUET, path, log=log):
            rows = [d for _l, d in parquet_rows(path)]
            picks = spread_pick(list(range(len(rows))), args.n_pos)
            sets["flux2_klein"] = dedupe([("row_%04d" % i, rows[i]) for i in picks])
            info["flux2_klein"] = {"source": FLUX2_PARQUET, "rows": len(rows)}
            del rows
    except Exception as e:
        info["flux2_klein"] = {"error": "%s: %s" % (type(e).__name__, str(e)[:160])}
    try:
        path = os.path.join(args.data_dir, "hf140k-test-00000-of-00002.parquet")
        if download(HF140K, path, HF140K_SIZE, log=log):
            got = {0: [], 1: []}
            for i, (lab, data) in enumerate(parquet_rows(path, ("label", "generator"))):
                if isinstance(lab, str):
                    lab = 1 if ("fake" in lab.lower() or "gan" in lab.lower()) else 0
                want = args.n_pos if lab == 1 else args.n_real
                if lab in got and len(got[lab]) < want:
                    got[lab].append(("row_%06d" % i, data))
                if len(got[0]) >= args.n_real and len(got[1]) >= args.n_pos:
                    break
            sets["stylegan"], sets["ffhq"] = dedupe(got[1]), dedupe(got[0])
            info["hf140k"] = {"source": HF140K}
    except Exception as e:
        info["hf140k"] = {"error": "%s: %s" % (type(e).__name__, str(e)[:160])}
    for key, fname, n in (("sd15", "text2img.zip", args.n_pos), ("imdbwiki", "wiki.zip", args.n_real)):
        try:
            sets[key], info[key] = collect_zip(DFF_BASE + fname, n, log)
        except Exception as e:
            info[key] = {"error": "%s: %s" % (type(e).__name__, str(e)[:160])}
    for url in LFW_URLS:
        if "lfw" in sets:
            break
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            got, idx = [], 0
            with urllib.request.urlopen(req, timeout=120) as r:
                tf = tarfile.open(fileobj=r, mode="r|gz")
                for m in tf:
                    if not m.isfile() or not m.name.lower().endswith(".jpg"):
                        continue
                    idx += 1
                    if idx % 13:
                        continue
                    got.append((m.name, tf.extractfile(m).read()))
                    if len(got) >= args.n_real:
                        break
            sets["lfw"] = dedupe(got)
            info["lfw"] = {"source": url}
        except Exception as e:
            info["lfw_" + str(LFW_URLS.index(url))] = {"error": "%s: %s" % (type(e).__name__, str(e)[:160])}
    log("collected", json.dumps({k: len(v) for k, v in sets.items()}))
    return sets, info


def news_variant(data, side=NEWS_SIDE, quality=NEWS_QUALITY):
    """Shrink so the shorter side is `side` (Lanczos, never enlarge), save as JPEG."""
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im.load()
    im = im.convert("RGB")
    w, h = im.size
    s = min(w, h)
    if s > side:
        im = im.resize((max(1, round(w * side / s)), max(1, round(h * side / s))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------

class HFClassifier:
    def __init__(self, key, threads):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        torch.set_num_threads(threads)
        self.torch = torch
        repo = HF_MODELS[key]
        self.proc = AutoImageProcessor.from_pretrained(repo)
        self.model = AutoModelForImageClassification.from_pretrained(repo).eval()
        labels = {int(i): str(l).lower() for i, l in self.model.config.id2label.items()}
        fake = [i for i, l in labels.items() if l in FAKE_LABELS]
        if len(fake) != 1:
            raise RuntimeError("cannot find the AI label in %s" % labels)
        self.fake = fake[0]
        self.name = key
        self.meta = {"repo": repo, "labels": labels, "fake_index": self.fake,
                     "commit": getattr(self.model.config, "_commit_hash", None)}

    def prob(self, data):
        from PIL import Image
        im = Image.open(io.BytesIO(data)).convert("RGB")
        x = self.proc(images=im, return_tensors="pt")
        with self.torch.inference_mode():
            logits = self.model(**x).logits
        return float(self.torch.softmax(logits.float(), dim=-1)[0, self.fake])


class UnivFD:
    def __init__(self, threads, data_dir, log):
        import torch
        import open_clip
        torch.set_num_threads(threads)
        self.torch = torch
        model, _t, _v = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
        self.model = model.eval()
        path = os.path.join(data_dir, "univfd_fc_weights.pth")
        if not download(UNIVFD_FC, path, log=log):
            raise RuntimeError("fc_weights.pth download failed")
        sd = torch.load(path, map_location="cpu", weights_only=True)
        for nest in ("model", "state_dict"):
            if isinstance(sd.get(nest), dict):
                sd = sd[nest]
        sd = {k.split(".")[-1]: v for k, v in sd.items() if k.split(".")[-1] in ("weight", "bias")}
        self.w, self.b = sd["weight"].float(), sd["bias"].float()
        self.name = "univfd"
        self.meta = {"clip": "ViT-L-14/openai", "fc_shape": list(self.w.shape)}

    def prob(self, data):
        from PIL import Image
        import numpy as np
        im = Image.open(io.BytesIO(data)).convert("RGB")
        w, h = im.size
        s = 224 / min(w, h)
        im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
        w, h = im.size
        left, top = (w - 224) // 2, (h - 224) // 2
        im = im.crop((left, top, left + 224, top + 224))
        a = (np.asarray(im, dtype=np.float32) / 255.0 - np.array(CLIP_MEAN, dtype=np.float32)) \
            / np.array(CLIP_STD, dtype=np.float32)
        x = self.torch.from_numpy(a.transpose(2, 0, 1).copy()).unsqueeze(0)
        with self.torch.inference_mode():
            f = self.model.encode_image(x).float()
            z = f @ self.w.t() + self.b
        return float(self.torch.sigmoid(z)[0, 0])


def load_detector(key, args, log):
    if key == "commfor":
        import commfor

        def fetch_file(url, path, size):
            return download(url, path, size, log=log)

        def fetch(url):
            st, final, body = http_get(url, timeout=60)
            return st, final, "", body
        path = os.path.join(args.data_dir, "commfor-model-384.safetensors")
        if not commfor.ensure_weights(path, fetch_file):
            raise RuntimeError("commfor weights download failed")
        det = commfor.CommFor(path, threads=args.threads)
        det.meta = {"repro": commfor.reproduce(det, fetch)}
        return det
    if key == "univfd":
        return UnivFD(args.threads, args.data_dir, log)
    return HFClassifier(key, args.threads)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

ARGS = None


def build_summary(by_det, meta):
    selection = select_winner(by_det)
    return {"version": VERSION, "fpr": FPR, "primary_condition": PRIMARY,
            "by_detector": by_det, "selection": selection,
            "best_by_set": per_set_best(by_det), "grades": grade(by_det, selection), **meta}


def main(argv=None):
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--n-pos", type=int, default=N_POS)
    ap.add_argument("--n-real", type=int, default=N_REAL)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--time-budget-min", type=float, default=280)
    ap.add_argument("--wait-prereg-min", type=float, default=180)
    ap.add_argument("--detectors", default=",".join(DETECTORS))
    args = ap.parse_args(argv)
    ARGS = args
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    logf = open(os.path.join(args.out_dir, "bench6_log.txt"), "a", encoding="utf-8")

    def log(*a):
        line = time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + " ".join(str(x) for x in a)
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    meta = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    meta["prereg"] = wait_for_prereg(args.wait_prereg_min, log)
    t0 = time.time()
    deadline = t0 + args.time_budget_min * 60
    sets, meta["data"] = collect_all(args, log, deadline)
    meta["n_by_set"] = {k: len(v) for k, v in sets.items()}
    variants = {"clean": sets, "news": {}}
    for k, items in sets.items():
        out = []
        for name, data in items:
            try:
                out.append((name, news_variant(data)))
            except Exception:
                out.append((name, None))
        variants["news"][k] = out
    scores_path = os.path.join(args.out_dir, "bench6_scores.jsonl")
    by_det = {}
    meta["detector_meta"] = {}
    with open(scores_path, "w", encoding="utf-8") as sf:
        for key in [d for d in args.detectors.split(",") if d]:
            if time.time() > deadline:
                meta["detector_meta"][key] = {"error": "deadline"}
                continue
            try:
                det = load_detector(key, args, log)
                meta["detector_meta"][key] = getattr(det, "meta", {})
            except Exception as e:
                meta["detector_meta"][key] = {"error": "%s: %s" % (type(e).__name__, str(e)[:200])}
                log("load failed", key, meta["detector_meta"][key]["error"])
                continue
            by_det[key] = {}
            for cond in CONDITIONS:
                per_set = {}
                for sname, items in variants[cond].items():
                    vals = []
                    for (name, data), (_n0, orig) in zip(items, sets[sname]):
                        p = None
                        if data is not None and time.time() < deadline:
                            try:
                                p = det.prob(data)
                            except Exception:
                                p = None
                        vals.append(p)
                        sf.write(json.dumps({"detector": key, "condition": cond, "set": sname,
                                             "member": name,
                                             "sha256": hashlib.sha256(orig).hexdigest(),
                                             "score": p}) + "\n")
                    per_set[sname] = vals
                by_det[key][cond] = summarise_detector(per_set)
                log("scored", key, cond, json.dumps({"t": by_det[key][cond]["threshold"],
                                                     "mean_modern_recall": by_det[key][cond]["mean_modern_recall"]}))
            del det
            gc.collect()
            with open(os.path.join(args.out_dir, "bench6_summary.json"), "w", encoding="utf-8") as fh:
                json.dump(build_summary(by_det, meta), fh, indent=1)
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    summary = build_summary(by_det, meta)
    with open(os.path.join(args.out_dir, "bench6_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    log("done", json.dumps({"selection": summary["selection"],
                            "grades": {k: v["verdict"] for k, v in summary["grades"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
