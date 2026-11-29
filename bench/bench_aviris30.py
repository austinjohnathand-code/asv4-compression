#!/usr/bin/env python3
"""
Phase C2 — Pre-Registered 30-Scene Unseen AVIRIS Holdout Benchmark.

Evaluates the FROZEN `./hnd3` binary (HND4 with FLAG_DWT_MASK) across 30
deterministically pre-registered, unseen full-resolution NASA AVIRIS radiance
cubes from HuggingFace `danjacobellis/aviris_1k_val` (66 parquet shards,
strictly excluding shard 00003 which holds `aviris_holdout.npy`).

Head-to-head bit-exact verified baselines on every single scene:
  - HND4 untiled k=0 (--crc, FLAG_DWT_MASK auto)
  - HND4 untiled k=6 (--crc, 7-layer progressive, FLAG_DWT_MASK auto)
  - HND4 tile=128 k=0 (random-access O(tile) RSS, FLAG_DWT_MASK auto)
  - HND4 tile=128 k=6 (random-access + 7-layer progressive, FLAG_DWT_MASK auto)
  - Official UAB/ESA Emporda CCSDS-123.0-B-1 (P=15 SA and P=3 SA)
  - LDU-RKLT + per-band libjxl cjxl 0.13 (-d 0 -e 7)

Reports exact win rate, median, mean, p95, best, and worst case deltas.
"""
import argparse
import concurrent.futures
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tifffile

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import phase1_codec as p1
import bench_hnd3 as bh

SEED = 20261129
EXCLUDED_SHARDS = {3}
HF_BASE = "https://huggingface.co/datasets/danjacobellis/aviris_1k_val/resolve/main/data"
HND3_BIN = str(ROOT / "hnd3")


def download_shard(shard_idx: int, dst: Path) -> Path:
    url = f"{HF_BASE}/validation-{shard_idx:05d}-of-00066.parquet"
    req = urllib.request.Request(url, headers={"User-Agent": "asv4-hnd3-bench/1.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as r, open(dst, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            return dst
        except Exception as e:
            if attempt == 2:
                raise
            time.sleep(2.0 * (attempt + 1))
    return dst


def extract_rows_from_parquet(pq_path: Path):
    """Yield (row_idx, origin_str, cube_bsq_i16) cleanly without huge Python-list bloat."""
    pf = pq.ParquetFile(pq_path)
    names = pf.schema_arrow.names
    img_col = "image" if "image" in names else ("data" if "data" in names else names[0])
    has_origin = "origin" in names
    tbl = pf.read(columns=[img_col] + (["origin"] if has_origin else []))
    n_rows = tbl.num_rows
    for r in range(n_rows):
        origin = str(tbl["origin"][r].as_py()) if has_origin else f"row{r}"
        cell = tbl[img_col][r].as_py()
        if isinstance(cell, dict) and "bytes" in cell:
            arr = tifffile.imread(io.BytesIO(cell["bytes"]))
        elif isinstance(cell, (bytes, bytearray)):
            arr = tifffile.imread(io.BytesIO(cell))
        else:
            arr = np.asarray(cell)
        if arr.ndim != 3:
            continue
        if arr.shape[2] == 224 and arr.shape[0] != 224:
            arr = np.transpose(arr, (2, 0, 1))
        # Verify big-endian byte-swap across the FULL strided cube (never a corner that could be all -50 swath border!)
        raw_i16 = np.ascontiguousarray(arr.astype("<i2", copy=False))
        swapped = np.ascontiguousarray(raw_i16.byteswap(), dtype="<i2")
        dx_raw = float(np.mean(np.abs(np.diff(raw_i16[::16, ::8, ::8].astype(np.int32), axis=2))))
        dx_swp = float(np.mean(np.abs(np.diff(swapped[::16, ::8, ::8].astype(np.int32), axis=2))))
        cube = swapped if dx_swp <= dx_raw else raw_i16
        assert int(cube.min()) > -10000, f"Unexpected endianness anomaly: min={cube.min()} max={cube.max()}"
        del cell, arr, raw_i16
        yield r, origin, cube


def run_hnd4(raw_path: Path, shape, extra_args, td: Path):
    B, H, W = shape
    out_p = td / "tmp.hnd4"
    dec_p = td / "tmp_dec.raw"
    p_enc = subprocess.run(
        [HND3_BIN, "enc", str(raw_path), str(out_p), "--shape", f"{B},{H},{W}",
         "--dtype", "i16", "--no-verify"] + extra_args,
        capture_output=True, text=True, check=True,
    )
    p_dec = subprocess.run(
        [HND3_BIN, "dec", str(out_p), str(dec_p)],
        capture_output=True, text=True, check=True,
    )
    assert "SHA256=PASS" in p_dec.stdout, f"HND4 SHA failed: {p_dec.stdout}"
    assert "CRC32C=PASS" in p_dec.stdout, f"HND4 CRC failed: {p_dec.stdout}"
    sz = out_p.stat().st_size
    n_samp = B * H * W
    bps = sz * 8.0 / n_samp
    dwt_m = re.search(r"dwt=(\d+)/(\d+)", p_enc.stdout)
    enc_m = re.search(r"(\d+\.\d+) MB/s", p_enc.stdout)
    dec_m = re.search(r"(\d+\.\d+) MB/s", p_dec.stdout)
    out_p.unlink(missing_ok=True)
    dec_p.unlink(missing_ok=True)
    return {
        "bytes": sz,
        "bps": bps,
        "dwt_active": int(dwt_m.group(1)) if dwt_m else B,
        "dwt_total": int(dwt_m.group(2)) if dwt_m else B,
        "enc_mbs": float(enc_m.group(1)) if enc_m else 0.0,
        "dec_mbs": float(dec_m.group(1)) if dec_m else 0.0,
    }


def eval_scene(shard_idx: int, row_idx: int, origin: str, cube: np.ndarray, skip_cjxl: bool = False):
    B, H, W = cube.shape
    n_samp = B * H * W
    n_bytes = cube.nbytes

    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        raw_p = td / "scene.raw"
        cube.tofile(raw_p)

        # 1) Frozen HND4 (4 modes)
        h_k0 = run_hnd4(raw_p, (B, H, W), ["--crc", "--base-k", "0"], td)
        h_k6 = run_hnd4(raw_p, (B, H, W), ["--crc", "--base-k", "6"], td)
        h_t0 = run_hnd4(raw_p, (B, H, W), ["--tile-size", "128", "--base-k", "0"], td)
        h_t6 = run_hnd4(raw_p, (B, H, W), ["--tile-size", "128", "--base-k", "6"], td)

        # 2) Official UAB/ESA Emporda CCSDS-123.0-B-1 (P=15 SA & P=3 SA in parallel!)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f15 = ex.submit(bh.bench_emporda_ccsds123, cube, 15, 0)
            f3 = ex.submit(bh.bench_emporda_ccsds123, cube, 3, 0)
            e15_res = f15.result()
            e3_res = f3.result()

        emp15 = None
        if e15_res is not None:
            eb, es, ds = e15_res
            emp15 = {"bytes": eb, "bps": eb * 8.0 / n_samp, "enc_mbs": n_bytes / 1e6 / es, "dec_mbs": n_bytes / 1e6 / ds}
        emp3 = None
        if e3_res is not None:
            eb, es, ds = e3_res
            emp3 = {"bytes": eb, "bps": eb * 8.0 / n_samp, "enc_mbs": n_bytes / 1e6 / es, "dec_mbs": n_bytes / 1e6 / ds}

        # 3) LDU-RKLT + per-band libjxl cjxl 0.13 (-d 0 -e 7)
        ldu_cjxl = None
        if not skip_cjxl:
            t_l0 = time.perf_counter()
            Y_spec, _spec_code, spec_bytes = p1.spectral_ldu_forward(cube.astype(np.int64), mode="auto")
            ldu_s = time.perf_counter() - t_l0
            hdr_b = len(spec_bytes)
            jres = bh.bench_cjxl_per_band(Y_spec, effort=7, n_workers=bh.N_CORES)
            if jres is not None:
                jb, jes, jds = jres
                tot_b = jb + hdr_b
                ldu_cjxl = {
                    "bytes": tot_b,
                    "bps": tot_b * 8.0 / n_samp,
                    "enc_mbs": n_bytes / 1e6 / (ldu_s + jes),
                    "dec_mbs": n_bytes / 1e6 / (ldu_s + jds),
                }
            del Y_spec

    return {
        "shard": shard_idx,
        "row": row_idx,
        "origin": origin,
        "shape": [B, H, W],
        "raw_mb": round(n_bytes / 1e6, 2),
        "vmin": int(cube.min()),
        "vmax": int(cube.max()),
        "hnd4_k0": h_k0,
        "hnd4_k6": h_k6,
        "hnd4_t128_k0": h_t0,
        "hnd4_t128_k6": h_t6,
        "emporda_p15": emp15,
        "emporda_p3": emp3,
        "ldu_cjxl": ldu_cjxl,
    }


def summarize_delta(name, a_vals, b_vals):
    d = np.array(a_vals) - np.array(b_vals)
    rel = (d / np.array(b_vals)) * 100.0
    wins = int(np.sum(d < 0))
    n = len(d)
    print(
        f"  {name:<36} | win={wins:>2d}/{n:<2d} ({100.0*wins/n:5.1f}%) | "
        f"med={np.median(d):+6.3f} b/s ({np.median(rel):+5.2f}%) | "
        f"mean={np.mean(d):+6.3f} | p95={np.percentile(d, 95):+6.3f} | "
        f"best={np.min(d):+6.3f} | worst={np.max(d):+6.3f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-scenes", type=int, default=30)
    ap.add_argument("--out-json", type=str, default="/tmp/aviris30_results.json")
    ap.add_argument("--skip-cjxl", action="store_true")
    args = ap.parse_args()

    bh.print_environment()
    rng = np.random.default_rng(SEED)
    candidates = [s for s in range(66) if s not in EXCLUDED_SHARDS]
    shard_order = [int(x) for x in rng.permutation(candidates)]
    print(f"\nPre-registered seed={SEED}, excluded={sorted(EXCLUDED_SHARDS)}, target N={args.n_scenes}")
    print(f"Shard order (first 25): {shard_order[:25]}\n")
    print(
        f"{'#':>2} | {'Shard:R':<7} | {'Shape':<13} | {'MB':>6} | {'DWT':>6} | "
        f"{'H4-k0':>6} | {'H4-k6':>6} | {'T128k0':>6} | {'T128k6':>6} | "
        f"{'Emp15':>6} | {'Emp3':>6} | {'LDUjxl':>6} | {'d(k6-E15)':>9}"
    )
    print("-" * 124)

    results = []
    # Resume support if interrupted
    out_p = Path(args.out_json)
    done_keys = set()
    if out_p.exists():
        try:
            results = json.loads(out_p.read_text())
            for r in results:
                done_keys.add((r["shard"], r["row"]))
            if results:
                print(f"[Resumed {len(results)} completed scenes from {out_p}]")
        except Exception:
            results = []

    with tempfile.TemporaryDirectory() as dl_dir_s:
        dl_dir = Path(dl_dir_s)
        # Keep only shards that aren't already fully present in done_keys? We still check per row,
        # and skip downloading shards whose rows are already known-complete ONLY if we track them;
        # simpler & exact: filter shard_order only if we haven't already finished it (or let it check cleanly).
        done_shards_full = set()
        # Any shard where we don't need to re-run: wait, some shards have 2 rows where 1 was pruned,
        # so only skip a shard if NONE of its rows were pruned — we pass --skip-shards or just check fast!
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as dl_ex:
            idx_ptr = 0
            fut = None
            while len(results) < args.n_scenes and idx_ptr < len(shard_order):
                cur_shard = shard_order[idx_ptr]
                if cur_shard in done_shards_full:
                    idx_ptr += 1
                    continue
                if fut is None:
                    cur_path = dl_dir / f"s{cur_shard:05d}.parquet"
                    download_shard(cur_shard, cur_path)
                else:
                    cur_path = fut.result()
                    fut = None

                # Kick off prefetch of NEXT shard immediately while benchmarking current shard
                if idx_ptr + 1 < len(shard_order) and len(results) + 1 < args.n_scenes:
                    nxt_shard = shard_order[idx_ptr + 1]
                    nxt_path = dl_dir / f"s{nxt_shard:05d}.parquet"
                    fut = dl_ex.submit(download_shard, nxt_shard, nxt_path)

                for r_idx, origin, cube in extract_rows_from_parquet(cur_path):
                    if len(results) >= args.n_scenes:
                        break
                    if (cur_shard, r_idx) in done_keys:
                        continue
                    rec = eval_scene(cur_shard, r_idx, origin, cube, skip_cjxl=args.skip_cjxl)
                    results.append(rec)
                    done_keys.add((cur_shard, r_idx))
                    out_p.write_text(json.dumps(results, indent=2))

                    n = len(results)
                    sh = f"{rec['shape'][0]}x{rec['shape'][1]}x{rec['shape'][2]}"
                    dwt_s = f"{rec['hnd4_k0']['dwt_active']}/{rec['hnd4_k0']['dwt_total']}"
                    e15_b = rec["emporda_p15"]["bps"] if rec["emporda_p15"] else float("nan")
                    e3_b = rec["emporda_p3"]["bps"] if rec["emporda_p3"] else float("nan")
                    jxl_b = rec["ldu_cjxl"]["bps"] if rec["ldu_cjxl"] else float("nan")
                    dk6 = rec["hnd4_k6"]["bps"] - e15_b
                    print(
                        f"{n:>2d} | {cur_shard:02d}:{r_idx:<4d} | {sh:<13} | {rec['raw_mb']:>6.1f} | {dwt_s:>6} | "
                        f"{rec['hnd4_k0']['bps']:>6.3f} | {rec['hnd4_k6']['bps']:>6.3f} | "
                        f"{rec['hnd4_t128_k0']['bps']:>6.3f} | {rec['hnd4_t128_k6']['bps']:>6.3f} | "
                        f"{e15_b:>6.3f} | {e3_b:>6.3f} | {jxl_b:>6.3f} | {dk6:>+9.3f}",
                        flush=True,
                    )
                cur_path.unlink(missing_ok=True)
                idx_ptr += 1

    print("\n" + "=" * 124)
    print(f"SUMMARY OVER N={len(results)} PRE-REGISTERED UNSEEN AVIRIS SCENES (Frozen ./hnd3 binary, seed={SEED})")
    print("=" * 124)
    k0 = [r["hnd4_k0"]["bps"] for r in results]
    k6 = [r["hnd4_k6"]["bps"] for r in results]
    t0 = [r["hnd4_t128_k0"]["bps"] for r in results]
    t6 = [r["hnd4_t128_k6"]["bps"] for r in results]
    e15 = [r["emporda_p15"]["bps"] for r in results]
    e3 = [r["emporda_p3"]["bps"] for r in results]
    jxl = [r["ldu_cjxl"]["bps"] for r in results if r["ldu_cjxl"] is not None]

    print(f"  Median b/s: HND4 k0={np.median(k0):.3f} | k6={np.median(k6):.3f} | t128 k0={np.median(t0):.3f} | t128 k6={np.median(t6):.3f} | Emporda P15={np.median(e15):.3f} | Emporda P3={np.median(e3):.3f} | LDU+cjxl={np.median(jxl):.3f}")
    print(f"  Mean   b/s: HND4 k0={np.mean(k0):.3f} | k6={np.mean(k6):.3f} | t128 k0={np.mean(t0):.3f} | t128 k6={np.mean(t6):.3f} | Emporda P15={np.mean(e15):.3f} | Emporda P3={np.mean(e3):.3f} | LDU+cjxl={np.mean(jxl):.3f}")
    dwt_pct = [100.0 * (1.0 - r["hnd4_k0"]["dwt_active"] / r["hnd4_k0"]["dwt_total"]) for r in results]
    print(f"  FLAG_DWT_MASK bypassed bands: median={np.median(dwt_pct):.1f}% (min={np.min(dwt_pct):.1f}%, max={np.max(dwt_pct):.1f}%)")
    print(f"  Median Dec MB/s: HND4 t128 k0={np.median([r['hnd4_t128_k0']['dec_mbs'] for r in results]):.1f} | HND4 t128 k6={np.median([r['hnd4_t128_k6']['dec_mbs'] for r in results]):.1f} | HND4 k0={np.median([r['hnd4_k0']['dec_mbs'] for r in results]):.1f} | Emporda P15={np.median([r['emporda_p15']['dec_mbs'] for r in results]):.1f} | LDU+cjxl={np.median([r['ldu_cjxl']['dec_mbs'] for r in results if r['ldu_cjxl']]):.1f}")
    print()
    summarize_delta("HND4 k=6      vs Emporda P=15 SA", k6, e15)
    summarize_delta("HND4 k=6      vs Emporda P=3  SA", k6, e3)
    summarize_delta("HND4 k=0      vs Emporda P=15 SA", k0, e15)
    summarize_delta("HND4 t128 k=6 vs Emporda P=15 SA", t6, e15)
    summarize_delta("HND4 t128 k=0 vs Emporda P=15 SA", t0, e15)
    if len(jxl) == len(results):
        summarize_delta("HND4 k=6      vs LDU+cjxl 0.13", k6, jxl)
        summarize_delta("HND4 t128 k=6 vs LDU+cjxl 0.13", t6, jxl)
    print(f"\nSaved full per-scene JSON to {out_p}")


if __name__ == "__main__":
    main()
