# Wire Format Specification (`WIRE_FORMAT.md`)

All multi-byte integers across `HND3`, `HND4`, and `ASV3`/`ASV4` are **little-endian**. Golden binary regression vectors are committed under [`tests/golden/`](tests/golden/) and verified in `test_phase4.py`.

---

## 1. HND3 (`VERSION = 3`, Single-Tile Container)

Fixed **62-byte header** (`HDR_SIZE = 62`), wire-compatible with [`phase3_codec.py`](phase3_codec.py):

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| 0 | 4 | `char[4]` | `magic` | `"HND3"` |
| 4 | 1 | `u8` | `version` | `3` |
| 5 | 1 | `u8` | `flags` | Bit 0: `FLAG_BLIND`, Bit 1: `FLAG_LOSSY`, Bit 2: `FLAG_RAW` |
| 6 | 1 | `u8` | `dt_code` | `1=i16`, `2=u16`, `3=i32` |
| 7 | 1 | `u8` | `spec_code` | `0=NONE`, `1=FULL_LDU`, `2=CLUSTERED_LDU` |
| 8 | 1 | `u8` | `n_lv` | 2D 5/3 wavelet levels (`0..8`) |
| 9 | 1 | `u8` | `spec_axis` | Spectral axis (`0=BSQ`, `1=BIL`, `2=BIP`) |
| 10 | 1 | `u8` | `base_k` | Base quality layer (`0` one-shot, `6` 7-layer progressive; `0..15`) |
| 11 | 1 | `u8` | `n_stripes` | Parallel band stripes (`1..min(64, B)`) |
| 12 | 2 | `u16` | `q_base` | Base deadzone quantizer (`1` for lossless) |
| 14 | 4 | `u32` | `d0` | Dimension 0 (`1..INT_MAX`) |
| 18 | 4 | `u32` | `d1` | Dimension 1 (`1..INT_MAX`) |
| 22 | 4 | `u32` | `d2` | Dimension 2 (`1..INT_MAX`) |
| 26 | 32 | `u8[32]` | `sha256` | SHA-256 of raw uncompressed little-endian `(d0, d1, d2)` bytes |
| 58 | 4 | `u32` | `spec_len` | Byte length of spectral model section (`0` when `FLAG_RAW` or `SPEC_NONE`) |

- **If `flags & FLAG_RAW`**: bytes `[62 .. 62 + d0*d1*d2*itemsize)` store the exact raw little-endian samples directly (never-worse-than-raw fallback).
- **Otherwise**: `spec_bytes` (`spec_len` B) is followed by base-layer stripes (`n_subs * n_stripes`) and refinement layers `k = base_k - 1 .. 0`.

---

## 2. HND4 (`VERSION = 4`, Streaming Tiled + CRC32C + Near-Lossless + Histogram LUT)

Fixed **84-byte header** (`HDR4_SIZE = 84`):

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| 0 | 4 | `char[4]` | `magic` | `"HND4"` |
| 4 | 1 | `u8` | `version` | `4` |
| 5 | 1 | `u8` | `flags` | `0x01=BLIND`, `0x02=LOSSY`, `0x04=RAW`, `0x08=TILED`, `0x10=CRC32C`, `0x20=NEAR_LOSSLESS`, `0x40=HIST_LUT` |
| 6 | 1 | `u8` | `dt_code` | `1=i16`, `2=u16`, `3=i32` |
| 7 | 1 | `u8` | `spec_code` | `0=NONE`, `1=FULL_LDU`, `2=CLUSTERED_LDU` |
| 8 | 1 | `u8` | `n_lv` | 2D 5/3 wavelet levels (`0..8`) |
| 9 | 1 | `u8` | `spec_axis` | Spectral axis (`0=BSQ`, `1=BIL`, `2=BIP`) |
| 10 | 1 | `u8` | `base_k` | Base quality layer (`0..15`) |
| 11 | 1 | `u8` | `n_stripes` | Band stripes (`1..min(64, B)`) |
| 12 | 12 | `u32[3]` | `d0, d1, d2` | Full cube shape (`1..INT_MAX`) |
| 24 | 8 | `u32[2]` | `tile_h, tile_w` | Spatial tile size (`1..INT_MAX`) |
| 32 | 8 | `u32[2]` | `n_ty, n_tx` | Tile grid (`n_ty * n_tx <= 65,536`) |
| 40 | 4 | `u32` | `max_error` | Guaranteed $L_\infty$ bound (`0` = lossless) |
| 44 | 32 | `u8[32]` | `sha256` | SHA-256 of raw uncompressed `(d0, d1, d2)` bytes |
| 76 | 4 | `u32` | `spec_len` | Byte length of `[hist_lut_prefix (optional)] + [ldu_spectral_model]` |
| 80 | 4 | `u32` | `header_crc` | Castagnoli CRC32C (`0x82F63B78`) over header bytes `0..79` + `spec_bytes` + `tile_index` |

### 2.1 File-Level `FLAG_RAW` (`flags & 0x04`)
- `spec_len == 0`, `max_error == 0`, `header_crc` covers header bytes `0..79` only, no Tile Index Table.
- Bytes `[84 .. 84 + d0*d1*d2*itemsize)` hold the exact raw little-endian cube (supports O(tile) `--tile TY,TX` slicing directly).

### 2.2 Optional Histogram LUT Prefix (`flags & 0x40`, lossless 16-bit only)
Stored at the start of `spec_bytes` before the LDU spectral model:
- **`fmt == 1` (`K <= 4096`)**: `u8(1)` + `u16(K)` + `K × (u16|i16)` strictly ascending values.
- **`fmt == 2` (`K > 4096`)**: `u8(2)` + `8192 B` 65,536-bit presence bitmap (key = `u16` value, or `i16 + 32768`).

### 2.3 Tile Index Table (`n_ty * n_tx × 140 B`)
Each `TileIndexEntry` (`140 B`): `offset (u64)`, `tile_bytes (u32)`, `layer_bytes[16] (u32)`, `layer_crc[16] (u32)`.
- **Compressed tile**: `layer_bytes[base_k] > 0`, `sum(layer_bytes[0..base_k]) <= tile_bytes`, each layer `k` verified independently by `layer_crc[k]`.
- **Per-tile stored-raw fallback** (lossless only): `layer_bytes[0..15] == 0`, `tile_bytes == B * th * tw * itemsize`, raw `(B, th, tw)` little-endian tile samples verified by `layer_crc[0]`.

---

## 3. ASV3 / ASV4 (`VERSION = 3 | 4`, Interleaved Streaming Container)

- **FileHeader (8 B)**: `"ASV3"`, `version (u8 = 3|4)`, `wlog (u8 ∈ [10, 27])`, `flags (u16 = 0)`.
- **Flush Groups (repeat until EOF)**: `GroupHeader (21 B)` (`tag=0x01`, `grp_uncomp`, `lm`, `lr`, `lx`, `ld=0`) + `S_META` (`lm` B zstd-compressed 24 B `MetaRecord`s) + `S_RAW` (`lr` B) + `S_XFORM` (`lx` B).
- **FileTrailer**: `TrailerHeader (17 B)` (`tag=0xFF`, `final_lens[4]`) + final `ZSTD_e_end` epilogues + `TrailerTail (40 B)` (`u64 total_orig_size` + `u8 sha256[32]`).
