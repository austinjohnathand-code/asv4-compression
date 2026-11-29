# Phase 4 Systems & Capability Report (`phase4-v4.0` — `libhnd3` + `HND4` + `libFuzzer/ASan`)

Phase 4 addresses every architectural and verification gap identified in the end-of-Phase-3 audit while preserving 100% bit-for-bit wire compatibility with **HND3 v3** ([`phase3_codec.py`](phase3_codec.py)):

1. **Modular C++20 Library & C99 ABI (`libhnd3.a` + [`include/hnd3.h`](include/hnd3.h))**: Split the monolithic 2,165-line `cpp/hnd3.cpp` into [`cpp/hnd3_core.hpp`](cpp/hnd3_core.hpp), [`cpp/hnd3_rans.hpp`](cpp/hnd3_rans.hpp), [`cpp/hnd3_lib.cpp`](cpp/hnd3_lib.cpp), and a thin CLI driver [`cpp/hnd3_cli.cpp`](cpp/hnd3_cli.cpp) (`./hnd3`), exposing both C++20 (`hnd3::encode`/`decode`/`encode_file`/`decode_file`/`inspect`/`crc32c`) and `extern "C"` (`hnd3_encode_buffer`/`hnd3_decode_buffer`/`hnd3_free`) APIs verified by a standalone C99 test harness.
2. **HND4 Streaming Spatial Tiling (`--tile-size T`), Tile-Row Strip Write Buffering, & Random-Access Tile Decode (`dec --tile TY,TX`)**: Bounds encode/decode RAM to `O(B · T²)` via strided file sampling (`≤ 16,384` pixels) for one shared global `LDU`-RKLT model followed by tile-by-tile streaming I/O, plus a bounded `≤ 64 MiB` multi-column tile-row strip write buffer for BSQ/BIL/BIP full-cube decodes. Cuts Peak Decode RSS on the `132.84 MB` AVIRIS holdout by **15.1×** (`2,169 MB → 144 MB`) while keeping full-scene disk decode at **`114.1 MB/s` (`91.6%` of untiled)** at `+0.051 b/s`.
3. **Per-Header & Per-Layer Castagnoli CRC32C (`--crc`, always on in HND4)**: Protects the 84 B header, optional `FLAG_HIST_LUT` prefix, shared `LDU` model, Tile Index Table, and every individual quality layer (`k = base_k..0`) of every tile—so **lossy progressive previews (`--stop-layer K`) and single-tile random-access decodes verify integrity (`CRC32C=PASS`)**.
4. **Guaranteed-$L_\infty$ Near-Lossless Coding (`--max-error E`) & CCSDS-123.0-B-2 Benchmark**: Uniform centered sample-domain quantizer guaranteeing `|x - x_hat| ≤ E` for all `i16`/`u16`/`i32` samples (including dtype min/max extremes), benchmarked head-to-head against the WHISPERS 2024 **NTNU CCSDS-123.0-B-2** verification model (Issue 2: Hybrid Entropy Coder + closed-loop near-lossless).
5. **Auto-Gated Reversible Monotonic Histogram Compaction LUT (`FLAG_HIST_LUT`, `--hist-lut auto|on|off`)**: Order-preserving 16-bit lossless palette compaction (`fmt=1` sparse ascending list for `K ≤ 4,096`; `fmt=2` 8 KB presence bitmap for `K > 4,096`) with a `> 240×`-separated sparsity auto-gate (`0%` false triggers on dense hyperspectral cubes). Drops `Cells3D` confocal microscopy `9.976 → 8.938 b/s` (**beating `cjxl 0.13` `9.618 b/s` by `−0.680 b/s` at `2.5×` faster decode**) and `Brain_MRI` `7.083 → 2.717 b/s` (`k=6`) / `2.796 b/s` (`k=0`, `160.5 MB/s`, closing `84%` of the gap to `cjxl`).
6. **Coverage-Guided `libFuzzer + ASan + UBSan` on Both `HND3`/`HND4` and `ASV4`**: Built and executed real LLVM 23.1.6 `libFuzzer + ASan + UBSan` harnesses ([`fuzz/fuzz_hnd3.cpp`](fuzz/fuzz_hnd3.cpp), [`fuzz/fuzz_asv4.cpp`](fuzz/fuzz_asv4.cpp)), caught and fixed one real signed-integer-overflow UB in `ldu_apply_stage`, proactively hardened all lifting/rANS/dequant/LUT arithmetic, and wired a `libFuzzer + ASan + UBSan` job into [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

> **Environment & Units**: Apple M3 Max (`16` logical CPUs, `128 GiB` RAM, macOS 27.2.1; Apple Clang 16.0.0 for release binaries, Homebrew LLVM 23.1.6 `clang++` for `libFuzzer + ASan + UBSan`). All sizes, RSS (from `/usr/bin/time -l`), and throughputs in this report use **decimal `MB = 10⁶ B`**. Reproduce via `python3 bench/bench_hnd3.py hnd4_tiled`, `python3 bench/bench_hnd3.py near_lossless`, and `python3 bench/bench_ccsds123_b2.py`.

---

## 1. HND4 Streaming Spatial Tiling: Peak RSS, Bitrate Delta, & Single-Tile Random Access

In `HND3 v3`, whole-cube `int64` working buffers drove Peak Encode/Decode RSS to `~17–22×` raw `i16` size (`2,979 / 2,169 MB` on the `132.84 MB` AVIRIS holdout). In `HND4 v4`, `encode_file` and `decode_file` stream one spatial tile `(B, th, tw)` at a time while sharing ONE global `LDU`-RKLT model (sampled via strided reads using `< 16 MB` RAM) and storing a compact `140 B/tile` Tile Index Table (`offset`, `tile_bytes`, `layer_bytes[16]`, `layer_crc32c[16]`).

All rows below were verified bit-exact lossless against the original uncropped raw files (`SHA256=PASS`, `CRC32C=PASS`).

### AVIRIS Holdout `(224, 745, 398)` — `132.84 MB` (`i16`)

| Format / Tile Grid | `k` | Bytes | `b/s` | Delta vs Untiled | Enc 16T | Dec 16T | **Enc RSS** | **Dec RSS** | 1-Tile Random Access (`lossless / k=6`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `HND3` untiled | `0` | `25,468,981` | `3.068` | base | `78.9 MB/s` | `124.6 MB/s` | `2,981 MB` | `2,169 MB` | — |
| **`HND4 tile=128` (`6×4`)** | `0` | `25,894,683` | `3.119` | **`+0.051`** | `75.6 MB/s` | **`114.1 MB/s`** | **`225 MB` (`13.2×↓`)** | **`144 MB` (`15.1×↓`)** | **`45.2 ms` / —** |
| **`HND4 tile=256` (`3×2`)** | `0` | `25,629,782` | `3.087` | **`+0.019`** | `82.0 MB/s` | **`119.3 MB/s`** | **`698 MB` (`4.3×↓`)** | **`427 MB` (`5.1×↓`)** | `93.9 ms` / — |
| `HND4 tile=512` (`2×1`) | `0` | `25,574,961` | `3.080` | `+0.013` | `79.2 MB/s` | `118.3 MB/s` | `2,809 MB` | `1,629 MB` | `215.4 ms` / — |
| `HND3` untiled | `6` | `24,408,930` | `2.940` | base | `61.7 MB/s` | `99.0 MB/s` | `2,931 MB` | `2,168 MB` | — |
| **`HND4 tile=128` (`6×4`)** | `6` | `25,336,106` | `3.052` | **`+0.112`** | `57.5 MB/s` | **`85.3 MB/s`** | **`222 MB` (`13.2×↓`)** | **`151 MB` (`14.4×↓`)** | **`63.7 ms` / `35.3 ms`** |
| **`HND4 tile=256` (`3×2`)** | `6` | `24,656,971` | `2.970` | **`+0.030`** | `66.1 MB/s` | **`96.7 MB/s`** | **`698 MB` (`4.2×↓`)** | **`437 MB` (`5.0×↓`)** | `127.1 ms` / `72.8 ms` |
| `HND4 tile=512` (`2×1`) | `6` | `24,501,560` | `2.951` | `+0.011` | `66.9 MB/s` | `98.5 MB/s` | `2,789 MB` | `1,628 MB` | `290.8 ms` / `163.5 ms` |

### Salinas `(204, 512, 217)` (`45.33 MB`), PaviaU `(103, 610, 340)` (`42.72 MB`), & Indian Pines `(200, 145, 145)` (`8.41 MB`)

| Dataset | Format / Tile Grid | `k` | `b/s` | Delta | Enc / Dec 16T | **Enc RSS** | **Dec RSS** | 1-Tile Random Access (`lossless / k=6`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Salinas** | `HND3` untiled | `0 / 6` | `4.657 / 4.628` | base | `58.5 / 121.3` (`k=0`) | `1,049 / 1,044 MB` | `755 MB` | — |
| **Salinas** | `HND4 tile=128` (`4×2`) | `0` | `4.737` | `+0.080` | `70.3 / 113.7 MB/s` | **`183 MB` (`5.7×↓`)** | **`108 MB` (`7.0×↓`)** | `33.9 ms` / — |
| **Salinas** | `HND4 tile=128` (`4×2`) | `6` | `4.754` | `+0.126` | `56.1 / 85.7 MB/s` | **`206 MB` (`5.1×↓`)** | **`119 MB` (`6.3×↓`)** | `50.6 ms` / `25.7 ms` |
| **Salinas** | `HND4 tile=256` (`2×1`) | `0 / 6` | `4.671 / 4.646` | `+0.014 / +0.019` | `71.9 / 120.5` (`k=0`) | `502 MB` | `292 MB` | `127.5 ms` (`k=0`) |
| **PaviaU** | `HND3` untiled | `0 / 6` | `6.366 / 6.354` | base | `90.2 / 136.0` (`k=0`) | `1,016 / 995 MB` | `711 MB` | — |
| **PaviaU** | `HND4 tile=128` (`5×3`) | `0` | `6.542` | `+0.176` | `88.2 / 123.7 MB/s` | **`121 MB` (`8.4×↓`)** | **`70 MB` (`10.2×↓`)** | `22.5 ms` / — |
| **PaviaU** | `HND4 tile=128` (`5×3`) | `6` | `6.626` | `+0.272` | `62.3 / 77.2 MB/s` | **`117 MB` (`8.5×↓`)** | **`81 MB` (`8.8×↓`)** | `36.2 ms` / `17.6 ms` |
| **PaviaU** | `HND4 tile=256` (`3×2`) | `0 / 6` | `6.416 / 6.438` | `+0.049 / +0.084` | `89.2 / 119.0` (`k=0`) | `493 MB` | `296 MB` | `28.5 ms` (`k=0`) |
| **Indian Pines** | `HND3` untiled | `0 / 6` | `6.485 / 6.561` | base | `90.4 / 143.6` (`k=0`) | `204 / 209 MB` | `141 / 150 MB` | — |
| **Indian Pines** | `HND4 tile=64` (`3×3`) | `0` | `7.162` | `+0.677` | `59.7 / 88.9 MB/s` | **`71 MB`** | **`33 MB`** | `15.0 ms` / — |
| **Indian Pines** | `HND4 tile=128` (`2×2`) | `0 / 6` | `6.734 / 6.921` | `+0.249 / +0.360` | `63.1 / 108.7` (`k=0`) | `173 MB` | `97 MB` | `7.3 ms` (`k=0`) |

**Engineering trade-off (and v4.0.2 tile-row strip I/O upgrade)**: Initially, multi-column BSQ tiled decode issued `O(B · H · n_tx)` small row writes (`688,128` 256-byte syscalls on AVIRIS `tile=128`), capping disk decode at `51.0 MB/s` (`59.9 MB/s` after `v4.0.1`). Adding a bounded `≤ 64 MiB` multi-column tile-row strip buffer in `decode_file()` (`22.8 MB` on AVIRIS `tile=128`, parallel scatter across bands/rows, flushed as `B` contiguous band chunks for BSQ or 1 contiguous chunk per tile-row for BIL/BIP, with automatic fallback for ultra-wide swaths `> 64 MiB`) lifted end-to-end AVIRIS `tile=128` disk decode from `59.9` to **`114.1 MB/s`** (`1.90×` vs. `v4.0.1`, `2.24×` vs. initial `v4.0`'s `51.0 MB/s`; `91.6%` of untiled `124.6 MB/s`) while keeping Peak Decode RSS at **`144 MB` (`15.1×` below untiled)** — and lifted Salinas, PaviaU, and Indian Pines `tile=128` disk decode by `+75%` to `+81%` (`91–94%` of untiled). Because Peak RSS scales with `O(B · T² + min(64 MiB, B · T · W))`, memory stays strictly bounded on multi-gigabyte swaths. Avoid `T=64` on small `145×145` cubes where 16-stripe rANS tables cost `+0.68 b/s`.

---

## 2. Guaranteed-$L_\infty$ Near-Lossless Coding (`--max-error E`) on Full Uncropped Scenes

HND4 implements a uniform centered sample-domain quantizer (`step = 2E + 1`, `q = sign(x) · floor((|x| + E) / step)`, `x_hat = clamp(q · step, dtype_min, dtype_max)`) before `LDU`-RKLT and 2D 5/3 lifting. Every sample across `i16`, `u16`, and `i32` (including `INT16_MIN/MAX`, `UINT16_MAX`, `INT32_MIN/MAX` tested in [`test_phase4.py`](test_phase4.py)) strictly satisfies `|x - x_hat| ≤ E`, verified by default-on `--verify` (`VERIFY=PASS(Linf<=E)`).

| Scene (`tile_size`) | `E=0` (Lossless) | `E=1` (`b/s` · `PSNR` · `SAM`) | `E=2` (`b/s` · `PSNR` · `SAM`) | `E=4` (`b/s` · `PSNR` · `SAM`) | `E=8` (`b/s` · `PSNR` · `SAM`) | Dec 16T (`E=1..8`) |
|---|---:|---:|---:|---:|---:|---:|
| **Indian Pines** (`untiled`) | `6.485 b/s` (`2.47×`) | `5.013` · `80.50 dB` · `0.015°` | `4.406` · `75.77 dB` · `0.026°` | `3.793` · `70.49 dB` · `0.048°` | `3.249` · `64.94 dB` · `0.091°` | `107–113 MB/s` |
| **Salinas** (`tile=256`) | `4.671 b/s` (`3.43×`) | `3.467` · `81.05 dB` · `0.031°` | `3.047` · `76.29 dB` · `0.054°` | `2.733` · `71.04 dB` · `0.099°` | `2.601` · `65.49 dB` · `0.187°` | `110–114 MB/s` |
| **PaviaU** (`tile=256`) | `6.416 b/s` (`2.49×`) | `5.021` · `79.82 dB` · `0.036°` | `4.482` · `75.05 dB` · `0.062°` | `3.933` · `69.82 dB` · `0.114°` | `3.499` · `64.26 dB` · `0.215°` | `104–109 MB/s` |
| **AVIRIS Holdout** (`tile=256`) | `3.087 b/s` (`5.18×`) | `2.478` · `68.26 dB` · `0.104°` | `2.087` · `63.86 dB` · `0.178°` | `1.651` · `57.97 dB` · `0.337°` | **`0.806`** (`19.85×`) · `53.73 dB` · `0.569°` | `94–116 MB/s` |

*(Every entry strictly verified `MaxErr == E` on decode with `CRC32C=PASS`.)*

---

## 3. Apples-to-Apples vs. Official CCSDS-123.0-B-2 (Issue 2: Hybrid Entropy Coder)

Benchmarked against the MIT-licensed WHISPERS 2024 **NTNU-SmallSat-Lab CCSDS-123.0-B-2 High-Level Verification Model** (verified bit-exact against official CCSDS `Test1-20190201` test vectors and the CNES reference encoder; standard `FULL` prediction, `WIDE_NEIGHBOR_ORIENTED` local sum, `BIL`, `HYBRID` entropy coder, `Ω=13`, `t_inc=64`, `ν_min=-1`, `ν_max=3`, near-lossless `φ=3/8, ψ=3/8`; reproducible via [`bench/bench_ccsds123_b2.py`](bench/bench_ccsds123_b2.py)). Because the NTNU verification model is pure Python (`~10k samples/s`), we ran **full uncropped Indian Pines `(200, 145, 145)`** plus **exact matched centered `(B, 64, 64)` crops** across all four scenes.

### 3.1 Full Uncropped `Indian Pines` `(200, 145, 145)` (`8.41 MB`)

| `E` ($L_\infty$) | CCSDS-123.0-B-2 (`P=3`, Hybrid) | B2 `PSNR` / `SAM` | **HND4 (`k=0`, CRC32C)** | HND4 `PSNR` / `SAM` | Delta (`HND4 − B2`) |
|---:|---:|---:|---:|---:|---:|
| **`E=0` (lossless)** | `3,456,794 B` (`6.577 b/s`) *(P=15: `6.544 b/s`)* | `∞` / `0.000°` | **`3,408,591 B` (`6.485 b/s`)** | `∞` / `0.000°` | **`−0.092 b/s`** (`−0.059` vs `P=15`) |
| `E=1` | **`2,563,682 B` (`4.877 b/s`)** | `80.50 dB` / `0.015°` | `2,634,985 B` (`5.013 b/s`) | `80.50 dB` / `0.015°` | `+0.136 b/s` |
| `E=2` | **`2,184,976 B` (`4.157 b/s`)** | `75.73 dB` / `0.026°` | `2,315,886 B` (`4.406 b/s`) | `75.77 dB` / `0.026°` | `+0.249 b/s` |
| `E=4` | **`1,762,323 B` (`3.353 b/s`)** | `70.50 dB` / `0.048°` | `1,993,930 B` (`3.793 b/s`) | `70.49 dB` / `0.048°` | `+0.441 b/s` |

### 3.2 All Four Scenes on Matched Centered `(B, 64, 64)` Crops

| Scene Crop | `E=0` B2 (`P=3 / P=15`) vs **HND4** | `E=1` B2 (`P=3`) vs **HND4** | `E=2` B2 (`P=3`) vs **HND4** | `E=4` B2 (`P=3`) vs **HND4** |
|---|---:|---:|---:|---:|
| **Indian Pines** `(200, 64, 64)` | `6.509 / 6.505` vs `6.816` (`+0.308`) | **`4.787`** vs `5.287` (`+0.500`) | **`4.066`** vs `4.636` (`+0.569`) | **`3.260`** vs `4.006` (`+0.746`) |
| **Salinas** `(204, 64, 64)` | `5.015 / 5.044` vs `5.153` (`+0.138`) | **`3.340`** vs `3.765` (`+0.425`) | **`2.649`** vs `3.273` (`+0.624`) | **`1.911`** vs `2.831` (`+0.920`) |
| **PaviaU** `(103, 64, 64)` | `6.783 / 6.849` vs `7.473` (`+0.690`) | **`5.372`** vs `5.875` (`+0.502`) | **`4.643`** vs `5.198` (`+0.555`) | **`3.774`** vs `4.465` (`+0.690`) |
| **AVIRIS Holdout** `(224, 64, 64)` | `3.052 / 3.038` vs `3.288` (`+0.236`) | **`1.510`** vs `2.340` (`+0.830`) | **`0.942`** vs `1.817` (`+0.875`) | **`0.473`** vs `1.538` (`+1.065`) |

### Honest Architectural Analysis (Where CCSDS-123.0-B-2 Wins vs. Where HND4 Wins)
- **Why CCSDS-123.0-B-2 beats HND4 cleanly in near-lossless (`+0.14` to `+1.07 b/s`)**: CCSDS-123.0-B-2 places the uniform scalar quantizer **inside the causal DPCM prediction loop** (`q_z(t) = quant(s_z(t) - s_hat_z(t))`) with **zero post-quantization lifting rounding noise**, and feeds the resulting zero-dominated stream into its 16-table **Hybrid Entropy Coder** (specifically engineered for sub-1-bit/sample coding, reaching `0.473 b/s` on AVIRIS at `E=4`). By contrast, HND4 applies open-loop sample-domain quantization *before* integer `LDU`-RKLT + 2D 5/3 lifting—so the integer lifting cascade injects an irreducible `~0.5–1.0`-unit rounding-noise floor in the *quantized* domain, which becomes a visible floor as `E` grows (`+0.44 b/s` on full Indian Pines at `E=4`, `+1.07 b/s` on low-entropy AVIRIS crop).
- **Why HND4 trailed on `64×64` lossless crops despite beating Issue 2 (`6.485 vs 6.544 b/s`) on full Indian Pines**: On a `64×64` crop (`4,096` pixels), HND4's `LDU` + 16-stripe rANS table headers cost `~0.3–0.6 b/s`, whereas on full scenes (`21k–296k` pixels) that header amortizes to `< 0.03 b/s`.
- **Where HND4 has clear systems advantages**: `94–116 MB/s` multi-core parallel decode (vs. strictly serial DPCM causal loops), single-stream 7-layer progressive previews (`0.6%–16%` of stream → `53–60 dB` with verified per-layer CRC32C), `22.5–63.7 ms` random-access single-tile decoding, and bounded `70–151 MB` streaming Decode RSS.

---

## 4. Auto-Gated Reversible Monotonic Histogram Compaction LUT (`FLAG_HIST_LUT`)

Scientific 16-bit 3D volumes outside hyperspectral imaging (confocal microscopy, medical MRI, non-linearly calibrated detectors) frequently occupy only a sparse subset of the 16-bit code space (e.g., `Brain_MRI` uses `226` squared intensities $k^2 \in [0, 51076]$ with `adj_ratio = 0.004`; `Cells3D` uses `10,749` non-adjacent intensities with `adj_ratio = 0.000`). Previously, those large empty gaps inflated 5/3 wavelet detail coefficients by `4–200×`, costing `7.083 b/s` on `Brain_MRI` and `9.976 b/s` on `Cells3D`.

`HND4` adds a zero-overhead, strictly order-preserving 16-bit histogram compaction LUT (`FLAG_HIST_LUT = 1 << 6`, `--hist-lut auto|on|off`) stored as a compact prefix inside `spec_bytes` (covered by `HeaderCRC32C`):
- **`fmt=1` (`K ≤ 4,096`)**: `1 + 2 + 2K` B strictly ascending value table (`455 B = 0.006 b/s` on `Brain_MRI`).
- **`fmt=2` (`K > 4,096`)**: `1 + 8,192` B raw 65,536-bit presence bitmap (`8,193 B = 0.017 b/s` on `Cells3D`).
- **Auto-gate (`--hist-lut auto`, default)**: Fires *only* on 16-bit lossless cubes when `K ≥ 2`, `K / span < 0.50`, `adj_pairs / (K - 1) < 0.50`, and `wire_bytes × 8 / N < 0.15 b/s`. Because all four dense hyperspectral cubes sit at `adj_ratio = 0.974–0.999` vs. `0.000–0.004` on sparse volumes (`> 240×` separation), dense hyperspectral cubes have a **0% trigger rate** and remain **byte-for-byte identical `HND3 v3`** (`0.000 b/s` delta). Because the map is strictly monotonic, progressive previews (`--stop-layer K`) map cleanly back onto the exact original palette via `inv[clamp(v, 0, K - 1)]`.

| Non-Hyperspectral 3D Volume | `HND3` (LUT off) | **HND4 `k=0` (`auto` & `--blind`)** | **HND4 `k=6` (7-layer)** | **HND4 `k=0` (`mode=none`)** | `cjxl 0.13 (-d 0 -e 7)` | Delta vs `cjxl` |
|---|---:|---:|---:|---:|---:|---:|
| **`Cells3D` Microscopy** `(60, 256, 256) u16` (`7.86 MB`) | `9.976 b/s` | **`8.938 b/s`** (`139.8 MB/s` dec; `--blind`: `136.4 MB/s`) | `9.024 b/s` (`102.0 MB/s`) | **`8.892 b/s`** (`143.4 MB/s`) | `9.618 b/s` (`55.7 MB/s`) | **`−0.680 b/s` (`2.5×` faster dec)** |
| **`Brain_MRI`** `(10, 256, 256) u16` (`1.31 MB`) | `7.083 b/s` | `2.796 b/s` (`160.5 MB/s` dec; `--blind`: `153.2 MB/s`) | **`2.717 b/s`** (`94.1 MB/s`) | `2.667 b/s` (`163.1 MB/s`) | **`1.883 b/s`** (`42.3 MB/s`) | `+0.834 b/s` (`84%` of gap closed; `3.8×` faster dec) |
| **Dense Hyperspectral (`Indian Pines` / `Salinas` / `PaviaU` / `AVIRIS`)** | `6.485 / 4.657 / 6.366 / 3.068` | **Identical (`0.000 b/s` delta, `HND3 v3`, `lut=0`)** | Identical | — | — | 0% false triggers |

*(Honest note: on `Brain_MRI`, `FLAG_HIST_LUT` closes `84%` of the gap to `cjxl` and beats `zstd -19` `4.226`, `CharLS` `6.185`, and `OpenJPEG` `6.749` easily; `cjxl`'s remaining `0.83 b/s` edge comes from its 2D MA-tree zero-block predictor on large flat zero-background corners.)*

---

## 5. Real Coverage-Guided `libFuzzer + ASan + UBSan` Results (LLVM 23.1.6)

Both codecs now have dedicated coverage-guided `libFuzzer` harnesses built with Homebrew LLVM 23.1.6 (`-O2 -g -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all`, `make fuzz`) and wired into GitHub Actions `ubuntu-latest` CI:

| Target | Harness | Seeds / Scope | Executed Units | Rate | New Coverage Units | Peak RSS | Findings & Fixes |
|---|---|---|---:|---:|---:|---:|---|
| **`HND3` v3 + `HND4` v4** | [`fuzz/fuzz_hnd3.cpp`](fuzz/fuzz_hnd3.cpp) | `v3 k=0/k=6/clust/blind` + `v4 tiled/NL/u16/i32` + `FLAG_HIST_LUT` + **`FLAG_DWT_MASK` (partial, all-plain, tiled, NL) & `FLAG_RAW` + `tests/golden/`**; exercises `inspect`, full decode, progressive preview, random-access tile, **and `verify_crc=false` deep parsing** | **81,785** + **47,764** + **6,183** (`FLAG_DWT_MASK` pass) | `199–1,837/s` | `841` + `1,235` + `465` | `495 MB` | **Caught 1 real UB** in initial pass at exec #24,975 (`__ubsan_handle_mul_overflow_abort` in `ldu_apply_stage`). Fixed via `__int128` + unsigned modular helpers. **0 crashes/ASan/UBSan/leaks post-fix across LUT & DWT-mask passes.** |
| **`ASV3` / `ASV4`** | [`fuzz/fuzz_asv4.cpp`](fuzz/fuzz_asv4.cpp) | Seeded across **all 7 transform IDs** + **`FLAG_REF_DELTA` (`TAG_DATA_REF_XOR`, exercising both `fref == nullptr` and `fref != nullptr`)** via `fmemopen()` into `asv3::run_decode` | **164,475** + **120,629** + **169,573** (`FLAG_REF_DELTA` pass) | `4,639–5,470/s` | `535` + `567` + `552` | `117 MB` | **0 crashes, 0 ASan errors, 0 UBSan errors, 0 leaks.** |

---

## 6. Verification Summary

- `make all` compiles `./asv4`, `./hnd2`, `libhnd3.a`, and `./hnd3` with **0 warnings** under `-Wall -Wextra`.
- `make test` passes **27/27 unit & integration tests** across `test_phase1.py`, `test_phase2.py`, `test_phase3.py`, and [`test_phase4.py`](test_phase4.py) (including `FLAG_DWT_MASK` untiled/tiled/progressive/random-access/all-plain/near-lossless/Indian-Pines tests and `ASV4 --ref` multi-group, unequal-length, adversarial zero-regression, missing/wrong-ref rejection, and `--threads` tests, plus UBSan + portable FIPS 180-4 SHA-256 + ARM64 NEON↔scalar bit-exact parity + C99 ABI + golden wire-format vectors + 5,000-iteration debug fuzz).
- **Post-release audit & v4.0.2–v4.0.3 upgrades**:
  - Fixed a latent signed `int64_t` overflow in `pack_rans_stripe` (`cpp/hnd3_rans.hpp`) on dense full-range `±1.9e9` `int32` cubes by factoring ONE shared `unsigned __int128` activity/EMA helper used identically by encoder and decoder.
  - Hardened `complete_pivoted_ldu` against degenerate/singular pivots and `int32_t` quantization overflows, added `std::endian::little` static check, added `layer_bytes` sum validation and full `ifstream` short-read/64-bit-overflow checks in `encode_file`/`decode_file`.
  - Optimized `HND4` streaming file I/O (`extract_tile_from_file` contiguous `≤ 4 MB` BSQ band-strip reads + `decode_file` `≤ 64 MiB` multi-column tile-row strip write buffer across BSQ/BIL/BIP), lifting AVIRIS `tile=128` (`k=0`) encode from `53.6 → 75.6–84.5 MB/s` and full-scene disk decode from `51.0 → 59.9 → 114.1 MB/s` (`2.24×` end-to-end across `v4.0.1` + `v4.0.2`; `91.6%` of untiled) at `144 MB` Decode RSS (`15.1×` below untiled).
  - Added auto-gated reversible monotonic histogram compaction LUT (`FLAG_HIST_LUT`, `--hist-lut auto|on|off`), lifting `Cells3D` past `cjxl 0.13` (`8.938 vs 9.618 b/s` at `2.5×` decode speed) and cutting `Brain_MRI` from `7.083` to `2.717–2.796 b/s` with `0%` false triggers on dense hyperspectral cubes.
  - Added header-only `hnd3::inspect_file`, strict `strtol`/`strtoull` CLI validation on both `./hnd3` and `./asv4` (closing an infinite-loop bug on `./asv4 c --block-mb 0`), and accurate `SHA256=` labels.
  - **v4.0.3 hardening & never-expand guarantee** (addressing independent x86-64 Linux audit + line-by-line C++ audit):
    - Fixed `tot64 * d2 > max_samples` 64-bit wrap bypass (`unsigned __int128` + `dim ≤ INT_MAX`), `B > 65535` silent `uint16_t` truncation, duplicate LDU permutation validation, NEON `int32` extreme-diagonal fallback guard, and encoder `uabs64()` parity in `pack_refine_stripe` / `encode_tile_layers`.
    - Eliminated redundant 3× subband RAM copies in `k=0` mode (cutting untiled AVIRIS `k=0` Peak RSS from `2,981 → 1,918 MB` Enc / `2,169 → 1,638 MB` Dec with zero wire change).
    - Added **never-worse-than-raw stored-raw fallbacks** in both `HND3` (`FLAG_RAW`, wire-compatible with `phase3_codec.py`) and `HND4` (per-tile CRC32C-protected raw fallback + file-level `FLAG_RAW` supporting O(tile) `--tile TY,TX`): drops `random (32,64,64)` from `1.151×/1.416× → 1.0002×/1.0003×` and tiny `smooth (12,24,24) tile=16` from `4.640× → 1.0061×`.
    - Exposed `mode_code` and `hist_lut_mode` in `hnd3_c_encode_opts` (C ABI), added `PORTABLE=1` in `Makefile`, committed [`WIRE_FORMAT.md`](WIRE_FORMAT.md) and golden regression vectors in [`tests/golden/`](tests/golden/) (`25/25` passing tests).

---

## 7. Real-Cube Entropy-Coder & Transform Ceiling Analysis ([`bench/measure_coder_ceiling.py`](bench/measure_coder_ceiling.py))

Before modifying the entropy coder, we ran a pre-registered ceiling measurement across all four uncropped real hyperspectral scenes:

| Uncropped Real Scene | `HND3 k0` | `HND3 k6` | `HND4 t128` | `LDU+5/3` Zero-Hdr Laplace | `t128` Zero-Hdr Laplace | `LDU+MED` Laplace | `Spec5/3+2D5/3` | `LDU+5/3` `H0` → **Per-Band DWT-Skip `H0`** | `LDU+cjxl` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Indian Pines** `(200, 145, 145)` | `6.485` | `6.561` | `6.734` | `6.414` | **`6.444`** (`−0.290`) | `6.620` | `6.638` | `6.401` → **`6.343`** (`94/200` skip, `−0.058`) | `6.558` |
| **Salinas** `(204, 512, 217)` | `4.657` | `4.628` | `4.737` | `4.693` | `4.699` (`−0.038`) | `4.744` | `4.997` | `4.675` → **`4.589`** (`173/204` skip, `−0.085`) | `4.043`* |
| **PaviaU** `(103, 610, 340)` | `6.366` | `6.354` | `6.542` | `6.418` | **`6.437`** (`−0.105`) | `6.798` | `6.598` | `6.398` → **`6.270`** (`92/103` skip, `−0.128`) | `6.558` |
| **AVIRIS Holdout** `(224, 745, 398)` | `3.068` | `2.940` | `3.119` | `3.098` | `3.093` (`−0.026`) | `3.298` | **`2.963`** | `3.024` → **`2.837`** (`215/224` skip, **`−0.187`**) | `2.868`* |

*Key empirical findings:*
1. **Why `LDU + cjxl` won on `Salinas` (`4.043` vs `4.628`) while losing on `Indian Pines` & `PaviaU`**: Forensic inspection shows **`Salinas.mat` contains `20.80%` exact all-204-band vertical pixel copies (`arr[:, y, x] == arr[:, y-1, x]`)** from nearest-neighbor orthorectification (`AVIRIS` likewise has `13.34%` exact `-50` nodata swath-border pixel copies, while `Indian Pines` and `PaviaU` have `0.00%`). `cjxl`'s Modular LZ77/North predictor codes exact pixel copies near-free, whereas 2D 5/3 wavelets smear them across neighbors.
2. **Falsified levers**: Plain 2D MED loses to 2D 5/3 on `4/4` real cubes (`+0.05..+0.38 b/s`), and Spectral 5/3 loses to `LDU`-RKLT on `3/4` real cubes (`+0.22..+0.34 b/s`; wins only on low-entropy AVIRIS due to full-LDU lifting noise). Rigid `β=1` Laplace eliminates tiled table bloat (`−0.03` to `−0.29 b/s` on `tile=128`), but trails static tables slightly on untiled `Salinas`/`PaviaU`/`AVIRIS` because tail PCs are Gaussian/zero-inflated rather than pure Laplace.
3. **Winning lever discovered (`4/4` real scenes)**: **Per-band adaptive 2D 5/3 DWT bypass on spatially white tail PCs** (`47%–96%` of all bands after `LDU`-RKLT!) cuts entropy on **every single real scene** (`−0.058`, `−0.085`, `−0.128`, **`−0.187 b/s` / `−6.2%` on AVIRIS** → `2.837 b/s` `H0`), skips `47–96%` of 2D DWT compute, and collapses `10` wavelet subbands to `1` on bypassed stripes (slashing tiled static-table overhead by up to `8×`).

---

## 8. Phase C1: Per-Band Adaptive 2D 5/3 DWT Bypass (`FLAG_DWT_MASK = 1 << 7`, HND4 v4.1)

Implemented in `HND4` (`--dwt-mask auto|on|off`, default `auto` on `HND4`, `100%` backward-compatible with `HND3 v3` and all pre-existing `HND4` golden vectors):
- Probes a centered contiguous spatial patch (`min(H, tile_h, 128) × min(W, tile_w, 128)`, capped `≤ 32 MB`) after `LDU`-RKLT and keeps 2D 5/3 lifting only on bands where `H0_dwt < H0_raw − 0.02`.
- Packs a `ceil(B/8)`-byte bitset inside `spec_bytes` (covered by `HeaderCRC32C`), partitioning stripes cleanly between DWT bands (`ns_d` stripes across `n_subs` subbands) and bypassed plain bands (`ns_p` stripes across `1` subband).
- **Result: `16/16` modes strictly smaller AND faster to decode (up to `+20.4%`) across all 4 uncropped real hyperspectral cubes** (all SHA-256 + CRC32C bit-exact PASS; `--bench` best-of-3):

| Real Scene | Mode | `DWT` Active | `dwt-mask off` (`b/s` · `Dec`) | **`dwt-mask on` (`b/s` · `Dec`)** | Delta (`b/s` · Dec Speed) |
|---|---|---:|---:|---:|---:|
| **Indian Pines** `(200×145×145)` | untiled `k=0` / `k=6` | `91/200` | `6.485` (`145.5`) / `6.561` (`101.4`) | **`6.432`** (`157.8`) / **`6.492`** (`110.2`) | **`−0.053` / `−0.069`** (`+8.5%`) |
| | `tile=128` `k=0` / `k=6` | `91/200` | `6.734` (`218.0`) / `6.921` (`104.3`) | **`6.607`** (`235.8`) / **`6.732`** (`122.7`) | **`−0.127` / `−0.189`** (`+8.2%` / `+17.6%`) |
| **Salinas** `(204×512×217)` | untiled `k=0` / `k=6` | `32/204` | `4.660` (`134.2`) / `4.628` (`100.5`) | **`4.604`** (`135.8`) / **`4.576`** (`103.7`) | **`−0.056` / `−0.052`** (`+3.2%`) |
| | `tile=128` `k=0` / `k=6` | `32/204` | `4.737` (`203.8`) / `4.754` (`128.5`) | **`4.644`** (`216.4`) / **`4.626`** (`134.6`) | **`−0.093` / `−0.128`** (`+6.2%`) |
| **PaviaU** `(103×610×340)` | untiled `k=0` / `k=6` | `7/103` | `6.340` (`143.5`) / `6.326` (`104.9`) | **`6.272`** (`157.1`) / **`6.262`** (`109.4`) | **`−0.068` / `−0.064`** (`+9.5%`) |
| | `tile=128` `k=0` / `k=6` | `7/103` | `6.542` (`219.9`) / `6.626` (`113.8`) | **`6.335`** (`252.2`) / **`6.359`** (`131.3`) | **`−0.207` / `−0.267`** (`+14.7%` / `+15.4%`) |
| **AVIRIS Holdout** `(224×745×398)` | untiled `k=0` / `k=6` | `4/224` | `3.078` (`139.5`) / `2.946` (`110.2`) | **`2.917`** (`148.4`) / **`2.854`** (`116.0`) | **`−0.161` / `−0.092`** (`+6.4%`) |
| | `tile=128` `k=0` / `k=6` | `4/224` | `3.119` (`193.9`) / `3.052` (`135.0`) | **`2.929`** (`233.4`) / **`2.874`** (`150.0`) | **`−0.190` / `−0.178`** (**`+20.4%`**) |

*Key milestones*: On **AVIRIS**, `HND4 k=6` (`2.854 b/s`) now beats both **`LDU + cjxl 0.13`** (`2.868 b/s`) and **`CCSDS-123 + 3D-rANS`** (`2.889 b/s`), while `tile=128 k=0` cuts the tiling penalty to just **`+0.012 b/s`** at `233.4 MB/s` decode (`+20.4%`). On **Indian Pines**, `HND4 k=0` widens its lossless margin over **CCSDS-123.0-B-2 (Hybrid)** (`6.432 vs 6.544 b/s`, `−0.112 b/s`). On non-hyperspectral 3D controls, `Brain_MRI` cleanly keeps `dwt=10/10` (`0` overhead, byte-identical) while full `Cells3D` (`120×256×256`) composes `FLAG_HIST_LUT + FLAG_DWT_MASK` (`lut=11759, dwt=47/120`), saving another `−0.052` to `−0.067 b/s` with faster decode.

---

## 9. Phase C2: Pre-Registered 30-Scene Unseen NASA AVIRIS Holdout ([`bench/bench_aviris30.py`](bench/bench_aviris30.py))

To answer the in-sample `N=4` critique rigorously, we froze `./hnd3` after Phase C1 and benchmarked **30 pre-registered, strictly unseen full-resolution NASA AVIRIS radiance cubes (`5.2+ GB` total)** drawn deterministically (`seed=20261129`, strictly excluding shard `00003` which holds `aviris_holdout.npy`) from HuggingFace `danjacobellis/aviris_1k_val` (all verified authentic byte-swapped radiance `min = -50` and 100% SHA-256 + CRC32C bit-exact):

| Comparison (`N = 30` Unseen AVIRIS Scenes, Frozen `./hnd3`) | Win Rate | Median Delta (`b/s` · `%`) | Mean Delta | p95 Delta | Best | Worst |
|---|---:|---:|---:|---:|---:|---:|
| **`HND4 tile=128 k=6`** vs. Official `Empordà` CCSDS-123 (`P=15` SA) | **26/30 (`86.7%`)** | **`−0.217 b/s` (`−7.44%`)** | `−0.208 b/s` | `+0.016 b/s` | `−0.489 b/s` | `+0.041 b/s` |
| **`HND4 untiled k=6`** vs. Official `Empordà` CCSDS-123 (`P=15` SA) | **27/30 (`90.0%`)** | **`−0.144 b/s` (`−4.83%`)** | `−0.158 b/s` | `+0.009 b/s` | `−0.400 b/s` | `+0.083 b/s` |
| **`HND4 untiled k=6`** vs. Official `Empordà` CCSDS-123 (`P=3` SA) | **29/30 (`96.7%`)** | **`−0.188 b/s` (`−6.30%`)** | `−0.192 b/s` | `−0.011 b/s` | `−0.408 b/s` | `+0.055 b/s` |
| **`HND4 tile=128 k=0`** vs. Official `Empordà` CCSDS-123 (`P=15` SA) | **21/30 (`70.0%`)** | **`−0.056 b/s` (`−2.20%`)** | `−0.053 b/s` | `+0.117 b/s` | `−0.215 b/s` | `+0.165 b/s` |
| **`HND4 untiled k=0`** vs. Official `Empordà` CCSDS-123 (`P=15` SA) | `12/30` (`40.0%`) | `+0.042 b/s` (`+1.34%`) | `+0.032 b/s` | `+0.247 b/s` | `−0.220 b/s` | `+0.414 b/s` |
| **`HND4 tile=128 k=6`** vs. `LDU-RKLT + cjxl 0.13 (-d 0 -e 7)` | `5/30` (`16.7%`) | `+0.158 b/s` (`+6.44%`) | `+0.186 b/s` | `+0.461 b/s` | `−0.114 b/s` | `+0.602 b/s` |
| **`HND4 untiled k=6`** vs. `LDU-RKLT + cjxl 0.13 (-d 0 -e 7)` | `5/30` (`16.7%`) | `+0.256 b/s` (`+10.40%`) | `+0.236 b/s` | `+0.565 b/s` | `−0.133 b/s` | `+0.690 b/s` |

*Aggregate summary (`N=30`)*:
- **Mean / Median bitrates**: `HND4 t128 k=6` = **`2.758` / `2.908 b/s`** · `HND4 k=6` = `2.808` / `2.895 b/s` · `HND4 t128 k=0` = `2.913` / `3.029 b/s` · `Empordà P=15` = `2.966` / `2.988 b/s` · `Empordà P=3` = `3.000` / `3.021 b/s` · `LDU+cjxl` = `2.572` / `2.569 b/s`.
- **Generalization of `FLAG_DWT_MASK`**: Bypassed a **median `93.1%` of bands** across all 30 unseen flight lines (`min 77.2%, max 100.0%`). Because static-table overhead collapsed, **tiled `HND4 tile=128 k=6` (`2.758 b/s` mean) actually beat untiled `HND4 k=6` (`2.808 b/s` mean) by `−0.050 b/s`** via per-tile rANS adaptation to swath-border vs. terrain non-stationarity!
- **Throughput (`N=30` median full-scene disk decode)**: `HND4 t128 k=0` = **`121.9 MB/s`** (`9.4×` faster than `Empordà P=15` `12.9 MB/s`, `3.1×` faster than 16-core `LDU+cjxl` `39.5 MB/s`), `HND4 t128 k=6` = **`91.2 MB/s`** (`7.1×` faster than `Empordà`, `2.3×` faster than `LDU+cjxl`).
- **Honest gap vs. `LDU + cjxl`**: `HND4` wins on the `5/30` densest, lowest-nodata cubes (by up to `−0.133 b/s`), while `LDU + cjxl` leads by median `0.158 b/s` on diagonal-swath scenes containing large `-50` nodata borders (peaking on scene `18:1` where >70% nodata lets `cjxl` LZ77 hit `0.375` vs. HND4 `0.977` vs. Empordà `1.466 b/s`).

---

## 10. Phase D: `ASV4` (`v4.2`) Throughput Upgrades & Streaming Reference-Delta (`--ref`)

### 10.1 Encode Throughput Speedup (Zero Wire-Format Change)
Added three zero-wire-change optimizations to [`v3/cpp/asv3.cpp`](v3/cpp/asv3.cpp): (1) **8-point-guarded stationary group lock** (after 2 consecutive uniform non-`T0` 16 MiB groups, checks 8 evenly spaced 16 KiB slices for `D_JS < 0.12` + `fast_confirm_probe` + LDM overlap before skipping full DP, unlocking instantly on any regime change), (2) **block-parallel NEON transforms & parallel `S_RAW`/`S_XFORM` flush-group threads**, and (3) **level-gated multi-threaded `zstd` workers** (`--threads N`, default auto `4T`, active only at `level ≤ 6` including auto-capped `T2_NIBROT` L3 so L19 `btultra2` streams suffer zero worker tree-warmup overhead):

| Real Public Dataset (`v3/corpus_real/`) | `v4.1` 1T Enc | **`v4.2` 4T (Default) / 8T L3 Enc** | Size (`v4.2` vs `v4.1`) | Decode (`MB/s`) | Scoring Work |
|---|---:|---:|---:|---:|---:|
| **`real_smollm2_bf16.safetensors`** (`269.1 MB`) | `208 MB/s` | **`466.0 MB/s` (`2.24×`) / `517.8 MB/s` (`2.49×`)** | `178.66 MB` (`170.38 MiB`, `−0.06 MiB`) | `900 MB/s` | `0.174×` (`4.9×↓`) |
| **`real_gpt2_f32.safetensors`** (`548.1 MB`) | `211 MB/s` | **`364.3 MB/s` (`1.73×`)** | `414.05 MB` (`394.87 MiB`, `−0.04 MiB`) | `1,180 MB/s` | `0.519×` (`1.8×↓`) |
| **`real_mixed_public.bin`** (`297.7 MB`) | `116 MB/s` (L3) | **`161.6 MB/s` (8T L3)** / `4.0 MB/s` (L19) | `86.01 MB` (L19, identical) | `919 MB/s` | `0.932×` |
| **`real_nyc_taxi_struct104.bin`** (`268.4 MB`) | `113 MB/s` (L3) | **`156.3 MB/s` (8T L3)** / `2.5 MB/s` (L19) | `37.77 MB` (L19, identical) | `908 MB/s` | `0.616×` |

### 10.2 Streaming Reference-Delta Mode (`asv4 c --ref base.bin` / `asv4 d --ref base.bin`)
Added $O(1)$-RAM lockstep streaming XOR delta (`FLAG_REF_DELTA = 0x0001` + 32 B `ref_sha256` after `FileHeader`, per-group adaptive `TAG_DATA = 0x01` vs. `TAG_DATA_REF_XOR = 0x02`). Because `T2_NIBROT` is bit-linear over GF(2), `T2_NIBROT(w_ft ^ w_base) == T2_NIBROT(w_ft) ^ T2_NIBROT(w_base)` concentrates near-zero sign/exponent deltas automatically while per-group probing guarantees **strictly zero regression** on unrelated references:

| Real LLM Checkpoint Delta Scenario (`--level 3`) | Standalone `ASV4` | **`ASV4 --ref` Delta** | Gain vs. Standalone | `XOR` Groups | Enc / Dec (`MB/s`) | Verified |
|---|---:|---:|---:|---:|---:|---|
| **SmolLM2-135M BF16 (`269.1 MB`)**: 50% frozen + 50% SFT (`σ = 1e-4`) | `178.68 MB` (`1.51×`) | **`15.31 MB` (`17.57×`)** | **`11.67×` smaller** | `17/17` | `259.5 / 691.3` | Bit-exact PASS |
| **SmolLM2-135M BF16 (`269.1 MB`)**: 100% full SFT (`σ = 1e-4`) | `178.68 MB` (`1.51×`) | **`32.12 MB` (`8.38×`)** | **`5.56×` smaller** | `17/17` | `339.7 / 595.2` | Bit-exact PASS |
| **SmolLM2-135M BF16 (`269.1 MB`)**: 100% full SFT (`σ = 1e-3`) | `178.69 MB` (`1.51×`) | **`85.28 MB` (`3.15×`)** | **`2.10×` smaller** | `17/17` | `260.7 / 563.8` | Bit-exact PASS |
| **GPT-2 FP32 (`548.1 MB`)**: 100% full SFT (`σ = 1e-4`) | `448.75 MB` (`1.22×`) | **`319.03 MB` (`1.72×`)** | **`1.41×` smaller** | `33/33` | `198.9 / 594.7` | Bit-exact PASS |
| **Adversarial Control**: SmolLM2 vs. unrelated `real_mixed_public.bin` | `178.67 MB` (`1.51×`) | **`178.67 MB` (`1.51×`)** | **`1.00×` (0% regression)** | **`0/17`** | `349.8 / 548.7` | Bit-exact PASS |
