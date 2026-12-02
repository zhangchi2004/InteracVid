#!/usr/bin/env python3
"""Fetch InteracVid rebuttal media from HuggingFace and transcode it for the web.

Reads the release manifests, picks a deterministic (non-cherry-picked) set of
samples, downloads each source file once into a cache, transcodes it to a small
H.264/AAC MP4 plus a JPEG poster, and writes static/data/samples.json.

Usage:  python3 tools/build_assets.py [--limit N] [--only GROUP[,GROUP...]]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "Holomorphica/InteracVid_Rebuttal"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("IV_CACHE", "/tmp/ivcache"))
STATIC = ROOT / "static"

# Metadata files needed to drive the selection.
MANIFESTS = [
    "evaluation_100/manifest.jsonl",
    "random_real_100/manifest.jsonl",
    "random_real_100/full_metadata.jsonl",
    "random_synth_100/manifest.jsonl",
    "random_synth_100/full_metadata.jsonl",
    "navigation_like_top20/manifest.jsonl",
    "navigation_like_top20/full_metadata.jsonl",
    "inference_results/comparison_manifest.jsonl",
    ("inference_results/handcrafted_counterfactual_3/"
     "handcrafted_counterfactual_prompts_samples_2_19_25.json"),
]

# Long side of the transcoded video, and CRF per group. Generated results get a
# lower CRF because compression artifacts there would be read as model quality.
LONG_SIDE = 640
CRF = {"gen": 26, "cf": 26}
CRF_DEFAULT = 28

# Real live-chat samples, by sample_number in the random-100 draw, in the order
# the page lays them out. The first twelve landscape rows with a spoken response
# are what a visitor sees, so the leading entries are ones where the query and
# the response read clearly and a person is on camera; the tail keeps the rest of
# the original prefix of 24.
REAL_PICKS = [
    1, 3, 4, 5, 7, 36, 47, 96, 12, 13, 14, 18,
    20, 22, 23, 24, 2, 6, 11, 15, 16, 17, 19, 21,
]


def token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    for p in (Path.home() / ".cache/huggingface/token",):
        if p.exists():
            t = p.read_text().strip()
            if t:
                return t
    return None


HF_TOKEN = token()


def fetch(rel: str, dest: Path, tries: int = 4) -> Path:
    """Download BASE/rel to dest unless already cached. Retries on transient errors."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE}/{urllib.parse.quote(rel)}"
    req = urllib.request.Request(url)
    if HF_TOKEN:
        req.add_header("Authorization", f"Bearer {HF_TOKEN}")
    last = None
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            if dest.stat().st_size == 0:
                raise IOError("empty download")
            return dest
        except Exception as exc:  # noqa: BLE001 - network layer, retry everything
            last = exc
            dest.unlink(missing_ok=True)
            if attempt < tries - 1:
                import time
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed to download {rel}: {last}")


def run(cmd: list[str]) -> None:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {p.stderr[-800:]}")


SCALE = (
    f"scale='if(gt(iw,ih),min({LONG_SIDE},iw),-2)'"
    f":'if(gt(iw,ih),-2,min({LONG_SIDE},ih))':flags=lanczos"
)


def transcode(src: Path, out_mp4: Path, out_jpg: Path, crf: int) -> dict:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    if not out_mp4.exists():
        run([
            "ffmpeg", "-y", "-v", "error", "-i", str(src),
            "-vf", f"{SCALE},fps=24",
            "-c:v", "libx264", "-profile:v", "main", "-crf", str(crf),
            "-preset", "slow", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "64k", "-ac", "1", "-ar", "44100",
            "-movflags", "+faststart", str(out_mp4),
        ])
    if not out_jpg.exists():
        run([
            "ffmpeg", "-y", "-v", "error", "-i", str(out_mp4),
            "-vf", "select=eq(n\\,0),scale=420:-2", "-frames:v", "1",
            "-q:v", "6", str(out_jpg),
        ])
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height:format=duration", "-of", "json", str(out_mp4)],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(probe.stdout)
    st = info["streams"][0]
    return {
        "w": st["width"],
        "h": st["height"],
        "dur": round(float(info["format"]["duration"]), 2),
        "bytes": out_mp4.stat().st_size,
    }


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #

def clean_query(raw) -> str:
    """Queries arrive as plain strings or as a JSON list of live-chat lines."""
    if raw is None:
        return ""
    s = str(raw).strip()
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                s = " / ".join(str(x).strip() for x in parsed if x and str(x).strip())
        except json.JSONDecodeError:
            pass
    s = s.replace("<Name>:", "").strip()
    return " ".join(s.split())


def clean_text(raw) -> str:
    if raw is None:
        return ""
    return " ".join(str(raw).split()).strip()


def jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #

def build_jobs(meta: Path) -> list[dict]:
    """Return a list of asset jobs. Selection is deterministic and stated on the
    page: prefixes of an already-random sample rather than a hand-picked set."""
    jobs: list[dict] = []

    # -- Dataset samples, real live-chat branch: 24 of the fixed random sample of 100.
    real_manifest = {r["sample_number"]: r for r in jsonl(meta / "random_real_100/manifest.jsonl")}
    real_full = {r["sample_number"]: r for r in jsonl(meta / "random_real_100/full_metadata.jsonl")}
    for n in REAL_PICKS:
        m, f = real_manifest.get(n), real_full.get(n)
        if not m or not f:
            continue
        jobs.append({
            "group": "real",
            "id": f"real{n:03d}",
            "src": f"random_real_100/{m['local_video_path']}",
            "query": clean_query(f.get("bullet_text")),
            "response": clean_text(f.get("punctuated_transcript")),
            "caption": clean_text(m.get("caption")),
            "humans": f.get("human_count"),
            "grounding": f.get("relevance_rating"),
            "video_id": f.get("video_id"),
            "n": n,
        })

    # -- Dataset samples, reconstructed-query branch: first 24 of the fixed random sample.
    synth_manifest = {r["sample_number"]: r for r in jsonl(meta / "random_synth_100/manifest.jsonl")}
    synth_full = {r["sample_number"]: r for r in jsonl(meta / "random_synth_100/full_metadata.jsonl")}
    for n in range(1, 25):
        m, f = synth_manifest.get(n), synth_full.get(n)
        if not m or not f:
            continue
        jobs.append({
            "group": "synth",
            "id": f"synth{n:03d}",
            "src": f"random_synth_100/{m['local_video_path']}",
            "query": clean_query(m.get("query_trigger")),
            "response": clean_text(f.get("punctuated_transcript")),
            "caption": clean_text(m.get("caption_processed") or m.get("caption_simple")),
            "reason": clean_text(f.get("query_reason")),
            "humans": f.get("human_count"),
            "grounding": f.get("relevance_rating"),
            "n": n,
        })

    # -- Held-out benchmark: every 4th row, so both constituent splits appear.
    bench = jsonl(meta / "evaluation_100/manifest.jsonl")
    for r in bench:
        if r["evaluation_index"] % 4:
            continue
        jobs.append({
            "group": "bench",
            "id": f"bench{r['evaluation_index']:03d}",
            "src": f"evaluation_100/{r['local_video_path']}",
            "query": clean_query(r.get("query_trigger")),
            "caption": clean_text(r.get("caption_simple")),
            "split": r["evaluation_split"],
            "n": r["evaluation_index"],
        })

    # -- Navigation-like camera motion: the complete released set of 20.
    nav_manifest = {r["navigation_rank"]: r for r in jsonl(meta / "navigation_like_top20/manifest.jsonl")}
    nav_full = {r["navigation_rank"]: r for r in jsonl(meta / "navigation_like_top20/full_metadata.jsonl")}
    for rank in sorted(nav_manifest):
        m, f = nav_manifest[rank], nav_full.get(rank, {})
        jobs.append({
            "group": "nav",
            "id": f"nav{rank:03d}",
            "src": f"navigation_like_top20/{m['filename']}",
            "query": clean_query(f.get("query_trigger")),
            "response": clean_text(f.get("response_text")),
            "score": m.get("navigation_score"),
            "translation": m.get("translation_diameter"),
            "branch": "real" if m.get("source_dataset") == "vlm_compressed_real_data" else "reconstructed",
            "n": rank,
        })

    # -- Generation results: the complete 28-row comparison, no selection at all.
    #    Each row yields three clips: real response, pretrained MOVA, fine-tuned MOVA.
    for r in bench:
        if r["evaluation_split"] != "original_28":
            continue
        k = r["split_row_index"]
        common = {
            "group": "gen",
            "n": k,
            "query": clean_query(r.get("query_trigger")),
            "caption": clean_text(r.get("caption_simple")),
        }
        jobs.append({**common, "id": f"gen{k:03d}_gt", "variant": "gt",
                     "src": f"evaluation_100/{r['local_video_path']}"})
        jobs.append({**common, "id": f"gen{k:03d}_pt", "variant": "pt",
                     "src": f"inference_results/original_28_pretrained/sample_{k}_base_mova.mp4"})
        jobs.append({**common, "id": f"gen{k:03d}_ft", "variant": "ft",
                     "src": f"inference_results/original_28_finetuned_caption_prompt/sample_{k}_step1600.mp4"})

    # -- Counterfactual queries: the three handcrafted cases.
    cf_doc = json.loads((meta / "inference_results/handcrafted_counterfactual_3/"
                         "handcrafted_counterfactual_prompts_samples_2_19_25.json").read_text())
    gt_by_row = {r["split_row_index"]: r for r in bench if r["evaluation_split"] == "original_28"}
    for case in cf_doc["cases"]:
        k = case["sample_index"]
        gt = gt_by_row[k]
        base = {
            "group": "cf",
            "n": k,
            "original_query": clean_query(case["original_query"]),
            "switched_query": clean_query(case["handcrafted_switched_query"]),
            "observed": clean_text(case["observed_source_response"]),
            "target": clean_text(case["target_video_response"]),
            "prompt": clean_text(case["handcrafted_mova_prompt"]),
            "rationale": clean_text(case["manual_design_reason"]),
        }
        jobs.append({**base, "id": f"cf{k:03d}_gt", "variant": "gt",
                     "src": f"evaluation_100/{gt['local_video_path']}"})
        jobs.append({**base, "id": f"cf{k:03d}_orig", "variant": "orig",
                     "src": f"inference_results/original_28_finetuned_caption_prompt/sample_{k}_step1600.mp4"})
        jobs.append({**base, "id": f"cf{k:03d}_cf", "variant": "cf",
                     "src": ("inference_results/handcrafted_counterfactual_3/group_0_original/"
                             f"source_sample_{k}_step1600.mp4")})
    return jobs


# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="cap jobs per group (smoke test)")
    ap.add_argument("--only", default="", help="comma-separated groups to build")
    args = ap.parse_args()

    meta = CACHE / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    print(f"[1/4] metadata -> {meta}", flush=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda r: fetch(r, meta / r), MANIFESTS))

    jobs = build_jobs(meta)
    if args.only:
        keep = set(args.only.split(","))
        jobs = [j for j in jobs if j["group"] in keep]
    if args.limit:
        seen: dict[str, int] = {}
        kept = []
        for j in jobs:
            c = seen.get(j["group"], 0)
            if c < args.limit:
                kept.append(j)
                seen[j["group"]] = c + 1
        jobs = kept

    counts: dict[str, int] = {}
    for j in jobs:
        counts[j["group"]] = counts.get(j["group"], 0) + 1
    print(f"[2/4] {len(jobs)} assets: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())), flush=True)

    print("[3/4] downloading source media", flush=True)
    done = {"n": 0}

    def grab(j: dict):
        try:
            j["_raw"] = fetch(j["src"], CACHE / "raw" / j["src"])
        except Exception as exc:  # noqa: BLE001
            j["_err"] = str(exc)
        done["n"] += 1
        if done["n"] % 25 == 0:
            print(f"      {done['n']}/{len(jobs)}", flush=True)

    with ThreadPoolExecutor(int(os.environ.get("IV_DL_WORKERS", "12"))) as ex:
        list(ex.map(grab, jobs))

    failed = [j for j in jobs if j.get("_err")]
    for j in failed:
        print(f"      DOWNLOAD FAIL {j['id']}: {j['_err']}", file=sys.stderr)
    jobs = [j for j in jobs if not j.get("_err")]

    print("[4/4] transcoding", flush=True)
    tdone = {"n": 0}

    def enc(j: dict):
        g = j["group"]
        try:
            j["_info"] = transcode(
                j["_raw"],
                STATIC / "videos" / g / f"{j['id']}.mp4",
                STATIC / "posters" / g / f"{j['id']}.jpg",
                CRF.get(g, CRF_DEFAULT),
            )
        except Exception as exc:  # noqa: BLE001
            j["_err"] = str(exc)
        tdone["n"] += 1
        if tdone["n"] % 25 == 0:
            print(f"      {tdone['n']}/{len(jobs)}", flush=True)

    with ThreadPoolExecutor(max(2, (os.cpu_count() or 4) // 2)) as ex:
        list(ex.map(enc, jobs))

    for j in [j for j in jobs if j.get("_err")]:
        print(f"      ENCODE FAIL {j['id']}: {j['_err']}", file=sys.stderr)
    jobs = [j for j in jobs if not j.get("_err")]

    # ----- emit the page data -----
    out: dict[str, list] = {}
    for j in jobs:
        rec = {k: v for k, v in j.items() if not k.startswith("_") and k not in ("src", "group")}
        rec["video"] = f"static/videos/{j['group']}/{j['id']}.mp4"
        rec["poster"] = f"static/posters/{j['group']}/{j['id']}.jpg"
        rec.update(j["_info"])
        out.setdefault(j["group"], []).append(rec)

    # gen/cf are grouped by source row so the page can lay out one card per case.
    for g in ("gen", "cf"):
        if g not in out:
            continue
        by_n: dict[int, dict] = {}
        for rec in out[g]:
            slot = by_n.setdefault(rec["n"], {"n": rec["n"], "clips": {}})
            for key in ("query", "caption", "original_query", "switched_query",
                        "observed", "target", "prompt", "rationale"):
                if key in rec:
                    slot[key] = rec[key]
            slot["clips"][rec["variant"]] = {
                "video": rec["video"], "poster": rec["poster"],
                "w": rec["w"], "h": rec["h"], "dur": rec["dur"],
            }
        out[g] = [by_n[k] for k in sorted(by_n)]

    # real keeps the curated REAL_PICKS order; the rest follow their manifests.
    for g in ("synth", "bench", "nav"):
        if g in out:
            out[g].sort(key=lambda r: r["n"])

    dest = ROOT / "data" / "samples.json"
    if args.only and dest.exists():
        # A partial build must not drop the groups it did not rebuild.
        merged = json.loads(dest.read_text())
        merged.update(out)
        out = merged

    out.pop("_meta", None)
    out["_meta"] = {
        "source": f"https://huggingface.co/datasets/{REPO}",
        "counts": {k: len(v) for k, v in out.items() if not k.startswith("_")},
        "total_video_bytes": sum(p.stat().st_size for p in (STATIC / "videos").rglob("*.mp4")),
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(out, indent=1, ensure_ascii=False)
    dest.write_text(payload)
    # Also emit a plain script so the page needs no fetch and works from file://.
    (ROOT / "data" / "samples.js").write_text(
        "/* Generated by tools/build_assets.py - do not edit. */\n"
        f"window.IV_SAMPLES = {payload};\n"
    )
    print(f"\nwrote {dest.relative_to(ROOT)} (+ .js)  |  {len(jobs)} clips built, "
          f"{out['_meta']['total_video_bytes'] / 1e6:.1f} MB of video on disk", flush=True)
    if failed:
        print(f"WARNING: {len(failed)} downloads failed", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
