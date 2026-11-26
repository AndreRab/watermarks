from __future__ import annotations

import math
import zlib
from typing import ClassVar

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from scipy import ndimage

from .base_watermark_transformer import BaseWaterMarkTransformer, DetectionResult


def _int_to_bits(val: int, width: int) -> list[int]:
    """Convert non-negative integer ``val`` into a big-endian list of ``width`` bits."""
    return [(val >> shift) & 1 for shift in range(width - 1, -1, -1)]


def _bits_to_int(bits: list[int]) -> int:
    """Convert a big-endian sequence of 0/1 bits into an integer."""
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


class _VGG16(nn.Module):
    """Pure-PyTorch VGG-16 backbone compatible with ``timm/vgg16.tv_in1k`` weights."""

    _CFG: ClassVar[list[int | str]] = [
        64,
        64,
        "M",
        128,
        128,
        "M",
        256,
        256,
        256,
        "M",
        512,
        512,
        512,
        "M",
        512,
        512,
        512,
        "M",
    ]

    def __init__(self, num_classes: int = 1000) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = 3
        for item in self._CFG:
            if item == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                out_channels = int(item)
                layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
                layers.append(nn.ReLU(inplace=False))
                in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=False),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=False),
            nn.Dropout(p=0.5),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logits, activations)`` where ``activations`` are rectified conv5_3 maps."""
        # features[:30] ends right after the ReLU of the last convolutional layer (conv5_3).
        activations = self.features[:30](x)
        pooled = self.features[30:](activations)
        flat = torch.flatten(self.avgpool(pooled), 1)
        logits = self.classifier(flat)
        return logits, activations


class _ArithmeticCoder:
    """32-bit exact integer adaptive arithmetic coder for lossless recovery metadata."""

    _TOP: ClassVar[int] = (1 << 32) - 1
    _HALF: ClassVar[int] = 1 << 31
    _QUARTER: ClassVar[int] = 1 << 30
    _THREE_QUARTERS: ClassVar[int] = 3 << 30
    _MAX_TOTAL: ClassVar[int] = 1 << 14

    @classmethod
    def _renormalize_encode(
        cls, low: int, high: int, underflow: int, out: list[int]
    ) -> tuple[int, int, int]:
        while True:
            if high < cls._HALF:
                out.append(0)
                if underflow:
                    out.extend([1] * underflow)
                    underflow = 0
            elif low >= cls._HALF:
                out.append(1)
                if underflow:
                    out.extend([0] * underflow)
                    underflow = 0
                low -= cls._HALF
                high -= cls._HALF
            elif low >= cls._QUARTER and high < cls._THREE_QUARTERS:
                underflow += 1
                low -= cls._QUARTER
                high -= cls._QUARTER
            else:
                break
            low = (low << 1) & cls._TOP
            high = ((high << 1) | 1) & cls._TOP
        return low, high, underflow

    @classmethod
    def _flush_encode(cls, low: int, underflow: int, out: list[int]) -> np.ndarray:
        underflow += 1
        if low < cls._QUARTER:
            out.append(0)
            out.extend([1] * underflow)
        else:
            out.append(1)
            out.extend([0] * underflow)
        return np.asarray(out, dtype=np.uint8)

    @classmethod
    def _init_decode_value(cls, bit_list: list[int]) -> tuple[int, int]:
        n_bits = len(bit_list)
        value = 0
        bit_pos = 0
        for _ in range(32):
            next_bit = bit_list[bit_pos] if bit_pos < n_bits else 0
            bit_pos += 1
            value = ((value << 1) | next_bit) & cls._TOP
        return value, bit_pos

    @classmethod
    def _renormalize_decode(
        cls, low: int, high: int, value: int, bit_list: list[int], bit_pos: int
    ) -> tuple[int, int, int, int]:
        n_bits = len(bit_list)
        while True:
            if high < cls._HALF:
                pass
            elif low >= cls._HALF:
                value -= cls._HALF
                low -= cls._HALF
                high -= cls._HALF
            elif low >= cls._QUARTER and high < cls._THREE_QUARTERS:
                value -= cls._QUARTER
                low -= cls._QUARTER
                high -= cls._QUARTER
            else:
                break
            low = (low << 1) & cls._TOP
            high = ((high << 1) | 1) & cls._TOP
            next_bit = bit_list[bit_pos] if bit_pos < n_bits else 0
            bit_pos += 1
            value = ((value << 1) | next_bit) & cls._TOP
        return low, high, value, bit_pos

    @classmethod
    def encode_symbols(cls, symbols: np.ndarray, num_symbols: int) -> np.ndarray:
        """Encode integer symbols in ``[0, num_symbols)`` using adaptive frequencies."""
        sym_list = np.asarray(symbols, dtype=np.int64).ravel().tolist()
        if not sym_list:
            return np.empty(0, dtype=np.uint8)

        freqs = [1] * num_symbols
        total = num_symbols
        low, high = 0, cls._TOP
        underflow = 0
        out: list[int] = []

        for s in sym_list:
            cum_low = sum(freqs[:s])
            cum_high = cum_low + freqs[s]
            rng = high - low + 1
            high = low + (rng * cum_high) // total - 1
            low = low + (rng * cum_low) // total

            low, high, underflow = cls._renormalize_encode(low, high, underflow, out)

            freqs[s] += 1
            total += 1
            if total >= cls._MAX_TOTAL:
                freqs = [max(1, f >> 1) for f in freqs]
                total = sum(freqs)

        return cls._flush_encode(low, underflow, out)

    @classmethod
    def decode_symbols(cls, bits: np.ndarray, count: int, num_symbols: int) -> np.ndarray:
        """Decode ``count`` integer symbols in ``[0, num_symbols)`` from encoded bits."""
        if count <= 0:
            return np.empty(0, dtype=np.int64)

        bit_list = np.asarray(bits, dtype=np.uint8).ravel().tolist()
        value, bit_pos = cls._init_decode_value(bit_list)

        freqs = [1] * num_symbols
        total = num_symbols
        low, high = 0, cls._TOP
        out: list[int] = []

        for _ in range(count):
            rng = high - low + 1
            scaled = ((value - low + 1) * total - 1) // rng
            cum_low = 0
            s = num_symbols - 1
            for cand in range(num_symbols):
                cum_next = cum_low + freqs[cand]
                if cum_next > scaled:
                    s = cand
                    cum_high = cum_next
                    break
                cum_low = cum_next
            else:
                cum_high = total

            out.append(s)
            high = low + (rng * cum_high) // total - 1
            low = low + (rng * cum_low) // total

            low, high, value, bit_pos = cls._renormalize_decode(low, high, value, bit_list, bit_pos)

            freqs[s] += 1
            total += 1
            if total >= cls._MAX_TOTAL:
                freqs = [max(1, f >> 1) for f in freqs]
                total = sum(freqs)

        return np.asarray(out, dtype=np.int64)

    @classmethod
    def encode_bits_markov1(cls, bits: np.ndarray) -> np.ndarray:
        """Encode binary bits using 2-context adaptive arithmetic coding (previous bit context)."""
        bit_list = np.asarray(bits, dtype=np.uint8).ravel().tolist()
        if not bit_list:
            return np.empty(0, dtype=np.uint8)

        counts = [[1, 1], [1, 1]]
        totals = [2, 2]
        ctx = 0
        low, high = 0, cls._TOP
        underflow = 0
        out: list[int] = []

        for b in bit_list:
            rng = high - low + 1
            split = low + (rng * counts[ctx][0]) // totals[ctx]
            if b == 0:
                high = split - 1
            else:
                low = split

            low, high, underflow = cls._renormalize_encode(low, high, underflow, out)

            counts[ctx][b] += 1
            totals[ctx] += 1
            if totals[ctx] >= cls._MAX_TOTAL:
                counts[ctx][0] = max(1, counts[ctx][0] >> 1)
                counts[ctx][1] = max(1, counts[ctx][1] >> 1)
                totals[ctx] = counts[ctx][0] + counts[ctx][1]
            ctx = b

        return cls._flush_encode(low, underflow, out)

    @classmethod
    def decode_bits_markov1(cls, encoded: np.ndarray, count: int) -> np.ndarray:
        """Decode ``count`` binary bits encoded with ``encode_bits_markov1``."""
        if count <= 0:
            return np.empty(0, dtype=np.uint8)

        enc_list = np.asarray(encoded, dtype=np.uint8).ravel().tolist()
        value, bit_pos = cls._init_decode_value(enc_list)

        counts = [[1, 1], [1, 1]]
        totals = [2, 2]
        ctx = 0
        low, high = 0, cls._TOP
        out: list[int] = []

        for _ in range(count):
            rng = high - low + 1
            split = low + (rng * counts[ctx][0]) // totals[ctx]
            if value < split:
                b = 0
                high = split - 1
            else:
                b = 1
                low = split
            out.append(b)

            low, high, value, bit_pos = cls._renormalize_decode(low, high, value, enc_list, bit_pos)

            counts[ctx][b] += 1
            totals[ctx] += 1
            if totals[ctx] >= cls._MAX_TOTAL:
                counts[ctx][0] = max(1, counts[ctx][0] >> 1)
                counts[ctx][1] = max(1, counts[ctx][1] >> 1)
                totals[ctx] = counts[ctx][0] + counts[ctx][1]
            ctx = b

        return np.asarray(out, dtype=np.uint8)


class _PairwisePEECoder:
    """Pairwise Prediction-Error Expansion (Ou et al., IEEE TIP 2013) for single-channel RDH."""

    _MAGIC: ClassVar[int] = 0x514A  # 'QJ'
    _FIXED_HEADER_BITS: ClassVar[int] = 48  # magic(16) + passes(8) + payload_len(24)
    _PASS_HEADER_BITS: ClassVar[int] = 48  # end_pair(24) + chunk_len(24)

    @staticmethod
    def _border_coords(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
        """Outer 1-pixel perimeter coordinates (disjoint from interior rhombus neighbors)."""
        rows = np.concatenate(
            [
                np.zeros(w, dtype=np.int64),
                np.arange(1, h - 1, dtype=np.int64),
                np.full(w, h - 1, dtype=np.int64),
                np.arange(h - 2, 0, -1, dtype=np.int64),
            ]
        )
        cols = np.concatenate(
            [
                np.arange(w, dtype=np.int64),
                np.full(h - 2, w - 1, dtype=np.int64),
                np.arange(w - 1, -1, -1, dtype=np.int64),
                np.zeros(h - 2, dtype=np.int64),
            ]
        )
        return rows, cols

    @staticmethod
    def _paired_coords(h: int, w: int, parity: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return sorted-by-row pairs ``((r1, c1), (r2, c2))`` in interior ``[2..h-3] x [2..w-3]``."""
        r1_parts: list[np.ndarray] = []
        c1_parts: list[np.ndarray] = []
        for i in range(2, h - 2):
            j_start = 2 if (i + 2) % 2 == parity else 3
            cols = np.arange(j_start, w - 4, 4, dtype=np.int64)
            if cols.size:
                r1_parts.append(np.full(cols.size, i, dtype=np.int64))
                c1_parts.append(cols)
        if not r1_parts:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, empty, empty
        r1 = np.concatenate(r1_parts)
        c1 = np.concatenate(c1_parts)
        return r1, c1, r1, c1 + 2

    @staticmethod
    def _rhombus_predict_and_complexity(
        work: np.ndarray, r: np.ndarray, c: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        n = work[r - 1, c]
        s = work[r + 1, c]
        w = work[r, c - 1]
        e = work[r, c + 1]
        pred = (n + s + w + e) >> 2
        rho = (
            np.abs(n - s)
            + np.abs(w - e)
            + np.abs(n - w)
            + np.abs(n - e)
            + np.abs(s - w)
            + np.abs(s - e)
        )
        return pred, rho

    @classmethod
    def embed(cls, channel: np.ndarray, payload_bits: np.ndarray) -> tuple[np.ndarray, int]:
        """Embed ``payload_bits`` losslessly into a 2D uint8 ``channel``, returning ``(stego, num_passes)``."""
        if channel.ndim != 2:
            raise ValueError("Pairwise PEE operates on a single 2D channel.")
        h, w = channel.shape
        if h < 16 or w < 16:
            raise ValueError(f"Image dimensions ({h}x{w}) are too small for Pairwise PEE RDH.")

        work = channel.astype(np.int32).copy()
        b_rows, b_cols = cls._border_coords(h, w)
        border_len = len(b_rows)
        max_half_passes = min(10, max(0, (border_len - cls._FIXED_HEADER_BITS) // cls._PASS_HEADER_BITS))
        if max_half_passes < 1:
            raise ValueError("Image perimeter too small to store Pairwise PEE auxiliary header.")

        border_reserve = cls._FIXED_HEADER_BITS + cls._PASS_HEADER_BITS * max_half_passes
        orig_border_lsbs = [int(work[b_rows[k], b_cols[k]] & 1) for k in range(border_reserve)]
        payload_list = np.asarray(payload_bits, dtype=np.uint8).ravel().tolist()
        rdh_stream = orig_border_lsbs + payload_list
        total_rdh_bits = len(rdh_stream)

        offset = 0
        pass_records: list[tuple[int, int]] = []

        for s in range(max_half_passes):
            if offset >= total_rdh_bits:
                break

            parity = s % 2
            r1, c1, r2, c2 = cls._paired_coords(h, w, parity)
            if len(r1) == 0:
                break

            # Pre-processing location map on paired pixels to eliminate 0/255 underflow/overflow.
            p_rows = np.concatenate([r1, r2])
            p_cols = np.concatenate([c1, c2])
            p_vals = work[p_rows, p_cols].tolist()
            lm_bits: list[int] = []
            for idx, v in enumerate(p_vals):
                if v == 0:
                    p_vals[idx] = 1
                    lm_bits.append(1)
                elif v == 255:
                    p_vals[idx] = 254
                    lm_bits.append(1)
                elif v == 1 or v == 254:
                    lm_bits.append(0)
            work[p_rows, p_cols] = np.asarray(p_vals, dtype=np.int32)

            lm_comp = (
                _ArithmeticCoder.encode_symbols(np.asarray(lm_bits, dtype=np.uint8), 2).tolist()
                if lm_bits
                else []
            )
            stream_s = _int_to_bits(len(lm_comp), 20) + lm_comp + rdh_stream[offset:]
            stream_len = len(stream_s)
            header_prefix_len = 20 + len(lm_comp)

            pred1, rho1 = cls._rhombus_predict_and_complexity(work, r1, c1)
            pred2, rho2 = cls._rhombus_predict_and_complexity(work, r2, c2)
            order = np.argsort(rho1 + rho2, kind="mergesort")

            r1_ord = r1[order].tolist()
            c1_ord = c1[order].tolist()
            r2_ord = r2[order].tolist()
            c2_ord = c2[order].tolist()
            v1_ord = work[r1[order], c1[order]].tolist()
            v2_ord = work[r2[order], c2[order]].tolist()
            p1_ord = pred1[order].tolist()
            p2_ord = pred2[order].tolist()

            ptr = 0
            end_pair = 0
            n_pairs = len(order)
            for idx in range(n_pairs):
                if ptr >= stream_len:
                    break
                pr1, pr2 = p1_ord[idx], p2_ord[idx]
                e1 = v1_ord[idx] - pr1
                e2 = v2_ord[idx] - pr2
                a1 = e1 if e1 >= 0 else -1 - e1
                a2 = e2 if e2 >= 0 else -1 - e2

                if a1 == 0 and a2 == 0:
                    b0 = stream_s[ptr]
                    ptr += 1
                    if b0 == 0:
                        na1, na2 = 0, 0
                    else:
                        b1 = stream_s[ptr] if ptr < stream_len else 0
                        if ptr < stream_len:
                            ptr += 1
                        na1, na2 = (1, 0) if b1 == 0 else (0, 1)
                elif a1 == 1 and a2 == 1:
                    b0 = stream_s[ptr]
                    ptr += 1
                    na1, na2 = (1, 1) if b0 == 0 else (2, 2)
                elif a1 >= 1 and a2 == 0:
                    b0 = stream_s[ptr]
                    ptr += 1
                    na1, na2 = (a1 + 1, 0) if b0 == 0 else (a1 + 1, 1)
                elif a1 == 0 and a2 >= 1:
                    b0 = stream_s[ptr]
                    ptr += 1
                    na1, na2 = (0, a2 + 1) if b0 == 0 else (1, a2 + 1)
                else:
                    na1, na2 = a1 + 1, a2 + 1

                u1 = na1 if e1 >= 0 else -1 - na1
                u2 = na2 if e2 >= 0 else -1 - na2
                v1_ord[idx] = pr1 + u1
                v2_ord[idx] = pr2 + u2
                end_pair = idx + 1

            if ptr <= header_prefix_len:
                raise ValueError(
                    "Insufficient Pairwise PEE RDH capacity to embed recovery metadata in cover image."
                )

            work[np.asarray(r1_ord[:end_pair], dtype=np.int64), np.asarray(c1_ord[:end_pair], dtype=np.int64)] = (
                np.asarray(v1_ord[:end_pair], dtype=np.int32)
            )
            work[np.asarray(r2_ord[:end_pair], dtype=np.int64), np.asarray(c2_ord[:end_pair], dtype=np.int64)] = (
                np.asarray(v2_ord[:end_pair], dtype=np.int32)
            )

            chunk_len = ptr - header_prefix_len
            offset += chunk_len
            pass_records.append((end_pair, chunk_len))

        if offset < total_rdh_bits:
            raise ValueError(
                f"Insufficient Pairwise PEE RDH capacity: embedded {offset}/{total_rdh_bits} bits "
                f"across {len(pass_records)} half-passes."
            )

        num_passes = len(pass_records)
        header_bits = (
            _int_to_bits(cls._MAGIC, 16)
            + _int_to_bits(num_passes, 8)
            + _int_to_bits(len(payload_list), 24)
        )
        for end_pair, chunk_len in pass_records:
            header_bits.extend(_int_to_bits(end_pair, 24))
            header_bits.extend(_int_to_bits(chunk_len, 24))

        for k, bit in enumerate(header_bits):
            r_k, c_k = b_rows[k], b_cols[k]
            work[r_k, c_k] = (work[r_k, c_k] & ~1) | bit

        return np.clip(work, 0, 255).astype(np.uint8), num_passes

    @classmethod
    def extract(cls, channel: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Reverse Pairwise PEE RDH on a 2D uint8 ``channel``, returning ``(restored, payload_bits)`` or ``None``."""
        if channel.ndim != 2:
            return None
        h, w = channel.shape
        if h < 16 or w < 16:
            return None

        work = channel.astype(np.int32).copy()
        b_rows, b_cols = cls._border_coords(h, w)
        border_len = len(b_rows)
        max_half_passes = min(10, max(0, (border_len - cls._FIXED_HEADER_BITS) // cls._PASS_HEADER_BITS))
        if max_half_passes < 1:
            return None
        border_reserve = cls._FIXED_HEADER_BITS + cls._PASS_HEADER_BITS * max_half_passes

        fixed = [int(work[b_rows[k], b_cols[k]] & 1) for k in range(cls._FIXED_HEADER_BITS)]
        magic = _bits_to_int(fixed[:16])
        if magic != cls._MAGIC:
            return None

        num_passes = _bits_to_int(fixed[16:24])
        payload_len = _bits_to_int(fixed[24:48])
        if num_passes < 1 or num_passes > max_half_passes:
            return None

        pass_header_end = cls._FIXED_HEADER_BITS + cls._PASS_HEADER_BITS * num_passes
        if pass_header_end > border_len:
            return None

        pass_bits = [
            int(work[b_rows[k], b_cols[k]] & 1) for k in range(cls._FIXED_HEADER_BITS, pass_header_end)
        ]
        pass_records: list[tuple[int, int]] = []
        for s in range(num_passes):
            base = s * cls._PASS_HEADER_BITS
            end_pair = _bits_to_int(pass_bits[base : base + 24])
            chunk_len = _bits_to_int(pass_bits[base + 24 : base + 48])
            pass_records.append((end_pair, chunk_len))

        chunks: list[list[int]] = [[] for _ in range(num_passes)]

        for s in range(num_passes - 1, -1, -1):
            end_pair, chunk_len = pass_records[s]
            parity = s % 2
            r1, c1, r2, c2 = cls._paired_coords(h, w, parity)
            if end_pair > len(r1):
                return None

            pred1, rho1 = cls._rhombus_predict_and_complexity(work, r1, c1)
            pred2, rho2 = cls._rhombus_predict_and_complexity(work, r2, c2)
            order = np.argsort(rho1 + rho2, kind="mergesort")

            r1_ord = r1[order[:end_pair]].tolist()
            c1_ord = c1[order[:end_pair]].tolist()
            r2_ord = r2[order[:end_pair]].tolist()
            c2_ord = c2[order[:end_pair]].tolist()
            v1_ord = work[r1[order[:end_pair]], c1[order[:end_pair]]].tolist()
            v2_ord = work[r2[order[:end_pair]], c2[order[:end_pair]]].tolist()
            p1_ord = pred1[order[:end_pair]].tolist()
            p2_ord = pred2[order[:end_pair]].tolist()

            extracted: list[int] = []
            for idx in range(end_pair):
                pr1, pr2 = p1_ord[idx], p2_ord[idx]
                u1 = v1_ord[idx] - pr1
                u2 = v2_ord[idx] - pr2
                b1 = u1 if u1 >= 0 else -1 - u1
                b2 = u2 if u2 >= 0 else -1 - u2

                if b1 == 0 and b2 == 0:
                    oa1, oa2 = 0, 0
                    extracted.append(0)
                elif b1 == 1 and b2 == 0:
                    oa1, oa2 = 0, 0
                    extracted.extend([1, 0])
                elif b1 == 0 and b2 == 1:
                    oa1, oa2 = 0, 0
                    extracted.extend([1, 1])
                elif b1 == 1 and b2 == 1:
                    oa1, oa2 = 1, 1
                    extracted.append(0)
                elif b1 == 2 and b2 == 2:
                    oa1, oa2 = 1, 1
                    extracted.append(1)
                elif b1 >= 2 and b2 == 0:
                    oa1, oa2 = b1 - 1, 0
                    extracted.append(0)
                elif b1 >= 2 and b2 == 1:
                    oa1, oa2 = b1 - 1, 0
                    extracted.append(1)
                elif b1 == 0 and b2 >= 2:
                    oa1, oa2 = 0, b2 - 1
                    extracted.append(0)
                elif b1 == 1 and b2 >= 2:
                    oa1, oa2 = 0, b2 - 1
                    extracted.append(1)
                else:
                    oa1, oa2 = b1 - 1, b2 - 1

                e1 = oa1 if u1 >= 0 else -1 - oa1
                e2 = oa2 if u2 >= 0 else -1 - oa2
                v1_ord[idx] = pr1 + e1
                v2_ord[idx] = pr2 + e2

            if end_pair > 0:
                work[np.asarray(r1_ord, dtype=np.int64), np.asarray(c1_ord, dtype=np.int64)] = np.asarray(
                    v1_ord, dtype=np.int32
                )
                work[np.asarray(r2_ord, dtype=np.int64), np.asarray(c2_ord, dtype=np.int64)] = np.asarray(
                    v2_ord, dtype=np.int32
                )

            if len(extracted) < 20:
                return None
            lm_comp_len = _bits_to_int(extracted[:20])
            need_len = 20 + lm_comp_len + chunk_len
            if len(extracted) < need_len:
                return None

            lm_comp = extracted[20 : 20 + lm_comp_len]
            chunks[s] = extracted[20 + lm_comp_len : need_len]

            # Restore 0/255 pixels recorded in the compressed location map.
            p_rows = np.concatenate([r1, r2])
            p_cols = np.concatenate([c1, c2])
            p_vals = work[p_rows, p_cols].tolist()
            boundary_indices = [idx for idx, v in enumerate(p_vals) if v == 1 or v == 254]
            if lm_comp_len > 0 and boundary_indices:
                lm_decoded = _ArithmeticCoder.decode_symbols(
                    np.asarray(lm_comp, dtype=np.uint8), len(boundary_indices), 2
                ).tolist()
                for idx, flag in zip(boundary_indices, lm_decoded):
                    if flag == 1:
                        p_vals[idx] = 0 if p_vals[idx] == 1 else 255
                work[p_rows, p_cols] = np.asarray(p_vals, dtype=np.int32)

        full_stream: list[int] = []
        for ch in chunks:
            full_stream.extend(ch)

        if len(full_stream) < border_reserve + payload_len:
            return None

        orig_border_lsbs = full_stream[:border_reserve]
        payload_bits = full_stream[border_reserve : border_reserve + payload_len]

        for k, bit in enumerate(orig_border_lsbs):
            r_k, c_k = b_rows[k], b_cols[k]
            work[r_k, c_k] = (work[r_k, c_k] & ~1) | bit

        return np.clip(work, 0, 255).astype(np.uint8), np.asarray(payload_bits, dtype=np.uint8)


class GradCamJndPeeWatermarkTransformer(BaseWaterMarkTransformer):
    """Reversible visible image watermarking based on Grad-CAM and JND (Qu et al., 2021)."""

    can_embed: ClassVar[bool] = True
    can_generate: ClassVar[bool] = False
    can_recover: ClassVar[bool] = True

    _IMAGENET_MEAN: ClassVar[tuple[float, float, float]] = (0.485, 0.456, 0.406)
    _IMAGENET_STD: ClassVar[tuple[float, float, float]] = (0.229, 0.224, 0.225)
    _JND_BG_KERNEL: ClassVar[np.ndarray] = (
        np.array(
            [
                [1, 1, 1, 1, 1],
                [1, 2, 2, 2, 1],
                [1, 2, 0, 2, 1],
                [1, 2, 2, 2, 1],
                [1, 1, 1, 1, 1],
            ],
            dtype=np.float64,
        )
        / 32.0
    )
    _SOBEL_X: ClassVar[np.ndarray] = (
        np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64) / 4.0
    )
    _SOBEL_Y: ClassVar[np.ndarray] = (
        np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64) / 4.0
    )

    def __init__(
        self,
        ratio: int = 2,
        block_size: int = 3,
        alpha: float = 0.6,
        beta: float = 0.5,
        secret_x0: float = 0.4,
        secret_lambda: float = 3.991,
        device: str = "cpu",
        model_id: str = "timm/vgg16.tv_in1k",
        model_filename: str = "model.safetensors",
        model_revision: str | None = None,
        default_watermark: Image.Image | np.ndarray | None = None,
        lazy_load_vgg: bool = True,
    ) -> None:
        if ratio < 1:
            raise ValueError("ratio must be >= 1.")
        if block_size < 1:
            raise ValueError("block_size must be >= 1.")
        if not (0.0 < secret_x0 < 1.0):
            raise ValueError("secret_x0 must lie strictly in (0, 1).")
        if not (3.99 < secret_lambda < 4.0):
            raise ValueError("secret_lambda must lie strictly in (3.99, 4.0) for chaotic regime.")

        self._ratio = int(ratio)
        self._block_size = int(block_size)
        self._alpha = float(alpha)
        self._beta = float(beta)
        self._secret_x0 = float(secret_x0)
        self._secret_lambda = float(secret_lambda)
        self._device = device
        self._model_id = model_id
        self._model_filename = model_filename
        self._model_revision = model_revision
        self._default_watermark = default_watermark
        self._vgg: _VGG16 | None = None
        if not lazy_load_vgg:
            self._ensure_vgg()

    def _ensure_vgg(self) -> _VGG16:
        if self._vgg is not None:
            return self._vgg
        ckpt_path = hf_hub_download(
            repo_id=self._model_id,
            filename=self._model_filename,
            revision=self._model_revision,
        )
        raw_state = load_file(ckpt_path, device="cpu")
        mapped_state: dict[str, torch.Tensor] = {}
        for key, tensor in raw_state.items():
            if key.startswith("features.") or key.startswith("classifier."):
                mapped_state[key] = tensor
            elif key == "pre_logits.fc1.weight":
                mapped_state["classifier.0.weight"] = tensor.reshape(4096, 512 * 7 * 7)
            elif key == "pre_logits.fc1.bias":
                mapped_state["classifier.0.bias"] = tensor
            elif key == "pre_logits.fc2.weight":
                mapped_state["classifier.3.weight"] = tensor.reshape(4096, 4096)
            elif key == "pre_logits.fc2.bias":
                mapped_state["classifier.3.bias"] = tensor
            elif key == "head.fc.weight":
                mapped_state["classifier.6.weight"] = tensor
            elif key == "head.fc.bias":
                mapped_state["classifier.6.bias"] = tensor

        model = _VGG16()
        model.load_state_dict(mapped_state, strict=True)
        model.to(self._device)
        model.eval().requires_grad_(False)
        self._vgg = model
        return model

    @staticmethod
    def _logistic_binary_sequence(length: int, x0: float, lam: float) -> np.ndarray:
        """Generate chaotic binary sequence via Eqs. (6)-(7): sorted rank index mod 2."""
        if length <= 0:
            return np.empty(0, dtype=np.uint8)
        seq = np.empty(length, dtype=np.float64)
        x = float(x0)
        for i in range(length):
            seq[i] = x
            x = lam * x * (1.0 - x)
        return (np.argsort(seq, kind="mergesort") & 1).astype(np.uint8)

    @staticmethod
    def _otsu_threshold(gray_u8: np.ndarray) -> int:
        hist = np.bincount(gray_u8.ravel(), minlength=256).astype(np.float64)
        total = gray_u8.size
        if total == 0:
            return 128
        probs = hist / total
        bins = np.arange(256, dtype=np.float64)
        omega = np.cumsum(probs)
        mu = np.cumsum(probs * bins)
        mu_t = mu[-1]
        denom = omega * (1.0 - omega)
        valid = denom > 1e-12
        if not np.any(valid):
            return 128
        between_var = np.zeros(256, dtype=np.float64)
        between_var[valid] = ((mu_t * omega[valid] - mu[valid]) ** 2) / denom[valid]
        max_var = float(between_var.max())
        if max_var <= 0.0:
            return 128
        return int(round(float(np.mean(np.flatnonzero(between_var >= max_var - 1e-12)))))

    def _roi_from_heatmap(self, heatmap: np.ndarray) -> dict:
        """Binarize the jet R-channel of a Grad-CAM heatmap and derive the square ROI (Eqs. 3-5)."""
        hm = np.asarray(heatmap, dtype=np.float64)
        cover_h, cover_w = hm.shape
        min_val = float(hm.min())
        max_val = float(hm.max())
        span = max_val - min_val
        has_signal = span > 1e-12
        norm_hm = (hm - min_val) / span if has_signal else np.zeros((cover_h, cover_w), dtype=np.float64)

        jet_rgb = matplotlib.colormaps["jet"](np.clip(norm_hm, 0.0, 1.0))[..., :3].astype(np.float64)
        r_chan_u8 = np.clip(np.round(jet_rgb[..., 0] * 255.0), 0, 255).astype(np.uint8)
        thresh = self._otsu_threshold(r_chan_u8)

        # In jet, R drops back toward 128 near v=1.0; protect the high-activation core and fill enclosed holes.
        binary_r = (r_chan_u8 > thresh) | (has_signal & (norm_hm >= 0.875))
        binary_r = ndimage.binary_fill_holes(binary_r)

        labeled, num_features = ndimage.label(binary_r, structure=np.ones((3, 3), dtype=np.int32))
        if num_features > 0:
            areas = np.bincount(labeled.ravel())[1:]
            best_label = int(np.argmax(areas)) + 1
            largest_component = labeled == best_label
            rows, cols = np.nonzero(largest_component)
            x_o = float(rows.mean())
            y_o = float(cols.mean())
            component_bbox = (int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max()))
        else:
            largest_component = np.zeros((cover_h, cover_w), dtype=bool)
            x_o = cover_h / 2.0
            y_o = cover_w / 2.0
            component_bbox = None

        # Eq. (3): Watermark side length as a multiple of 2*l (clamped to fit cover image).
        step = 2 * self._block_size
        h_cand = int(math.ceil(cover_h / (self._ratio * step))) * step
        w_cand = int(math.ceil(cover_w / (self._ratio * step))) * step
        side = min(h_cand, w_cand)
        max_side = min((cover_h // step) * step, (cover_w // step) * step)
        if max_side >= self._block_size:
            side = min(side, max_side)
        side = max(self._block_size, (side // self._block_size) * self._block_size)
        h = w = side

        # Eqs. (4)-(5): Top-left coordinate (row=x_w, col=y_w) clamped inside cover boundaries.
        x_w = int(np.clip(round(x_o - h / 2.0), 0, cover_h - h))
        y_w = int(np.clip(round(y_o - w / 2.0), 0, cover_w - w))

        return {
            "roi_box": (x_w, y_w, h, w),
            "roi_center": (x_o, y_o),
            "component_bbox": component_bbox,
            "heatmap": norm_hm,
            "jet_heatmap": (jet_rgb * 255.0).round().astype(np.uint8),
            "binary_r": binary_r,
            "largest_component": largest_component,
            "num_components": int(num_features),
            "otsu_threshold": int(thresh),
        }

    def select_roi(self, media: Image.Image, target_class: int | None = None) -> dict:
        """Locate the main protected subject via Grad-CAM and derive the square ROI (Section 3.1)."""
        model = self._ensure_vgg()
        rgb_img = media.convert("RGB")
        cover_w, cover_h = rgb_img.size

        resized = rgb_img.resize((224, 224), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        mean = np.asarray(self._IMAGENET_MEAN, dtype=np.float32)
        std = np.asarray(self._IMAGENET_STD, dtype=np.float32)
        norm_arr = (arr - mean) / std
        inp = torch.from_numpy(norm_arr).permute(2, 0, 1).unsqueeze(0).to(self._device)

        with torch.enable_grad():
            inp = inp.detach().requires_grad_(True)
            logits, activations = model(inp)
            num_classes = int(logits.shape[1])
            if target_class is not None and not (0 <= int(target_class) < num_classes):
                raise ValueError(f"target_class must be in [0, {num_classes}), got {target_class}.")
            cls_idx = int(logits.argmax(dim=1).item()) if target_class is None else int(target_class)
            grads = torch.autograd.grad(logits[0, cls_idx], activations, retain_graph=False)[0]
            # Eq. (1): GAP over spatial dimensions of gradient map.
            weights = grads.mean(dim=(2, 3), keepdim=True)
            # Eq. (2): ReLU of weighted linear combination of activations.
            cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
            cam_up = F.interpolate(cam, size=(cover_h, cover_w), mode="bilinear", align_corners=False)

        heatmap = cam_up[0, 0].detach().cpu().numpy().astype(np.float64)
        roi_info = self._roi_from_heatmap(heatmap)
        roi_info["predicted_class"] = cls_idx
        return roi_info

    def compute_jnd(self, channel: np.ndarray) -> np.ndarray:
        """Compute Wu et al. (2017) Enhanced JND threshold map with pattern complexity."""
        img = np.asarray(channel, dtype=np.float64)
        bg_lum = ndimage.convolve(img, self._JND_BG_KERNEL, mode="reflect")
        lum_adapt = np.where(
            bg_lum <= 127.0,
            17.0 * (1.0 - np.sqrt(np.maximum(bg_lum, 0.0) / 127.0)) + 3.0,
            (3.0 / 128.0) * (bg_lum - 127.0) + 3.0,
        )

        gx = ndimage.convolve(img, self._SOBEL_X, mode="reflect")
        gy = ndimage.convolve(img, self._SOBEL_Y, mode="reflect")
        grad_mag = np.sqrt(gx * gx + gy * gy)
        orientation = np.arctan2(gy, gx)

        num_bins = 30
        bin_idx = np.clip(
            np.floor((orientation + np.pi) / (2.0 * np.pi) * num_bins).astype(np.int32),
            0,
            num_bins - 1,
        )
        active = grad_mag > 3.0
        pattern_complexity = np.zeros_like(img, dtype=np.float64)
        for b in range(num_bins):
            has_bin = ndimage.maximum_filter((bin_idx == b) & active, size=7, mode="reflect")
            pattern_complexity += has_bin.astype(np.float64)

        contrast_mask = 0.115 * (16.0 * np.power(grad_mag, 2.4)) / (grad_mag * grad_mag + 26.0 * 26.0)
        pattern_mask = contrast_mask * (
            1.0 + (1.8 * np.power(pattern_complexity, 2.1)) / (pattern_complexity * pattern_complexity + 160.0)
        )

        # Nonlinear Additivity Model for Masking (NAMM).
        jnd = lum_adapt + pattern_mask - 0.3 * np.minimum(lum_adapt, pattern_mask)
        return np.maximum(jnd, 1e-6)

    @staticmethod
    def _prepare_binary_watermark(
        payload: Image.Image | np.ndarray, target_h: int, target_w: int
    ) -> np.ndarray:
        if isinstance(payload, Image.Image):
            wm_img = payload.convert("L")
        else:
            arr = np.asarray(payload)
            if arr.ndim == 3:
                arr = arr.mean(axis=2)
            scale = 255.0 if arr.max() <= 1.0 else 1.0
            wm_img = Image.fromarray(np.clip(arr * scale, 0, 255).astype(np.uint8))
        resized = wm_img.resize((target_w, target_h), Image.Resampling.NEAREST)
        return (np.asarray(resized, dtype=np.uint8) >= 128).astype(np.uint8)

    @staticmethod
    def _recovery_crc16(
        cover_h: int,
        cover_w: int,
        x_w: int,
        y_w: int,
        h: int,
        w: int,
        theta_vals: np.ndarray,
        orig_bits: np.ndarray,
    ) -> int:
        payload = (
            bytes([cover_h & 0xFF, cover_w & 0xFF])
            + x_w.to_bytes(4, "big")
            + y_w.to_bytes(4, "big")
            + h.to_bytes(4, "big")
            + w.to_bytes(4, "big")
            + theta_vals.tobytes()
            + orig_bits.tobytes()
        )
        return zlib.crc32(payload) & 0xFFFF

    def _embed_channel(
        self,
        channel: np.ndarray,
        wm_bin: np.ndarray,
        roi_box: tuple[int, int, int, int],
        d_block: np.ndarray,
    ) -> dict:
        cover_h, cover_w = channel.shape
        x_w, y_w, h, w = roi_box
        blk = self._block_size
        nh, nw = h // blk, w // blk

        jnd_map = self.compute_jnd(channel)
        roi = channel[x_w : x_w + h, y_w : y_w + w].astype(np.int32)
        roi_jnd = jnd_map[x_w : x_w + h, y_w : y_w + w]

        roi_blocks = roi.reshape(nh, blk, nw, blk).transpose(0, 2, 1, 3)
        wm_blocks = wm_bin.reshape(nh, blk, nw, blk).transpose(0, 2, 1, 3).astype(np.int32)
        jnd_blocks = roi_jnd.reshape(nh, blk, nw, blk).transpose(0, 2, 1, 3)

        # Eq. (9): White block iff all blk*blk pixels are 1.
        is_white = wm_blocks.sum(axis=(2, 3)) >= (blk * blk)

        thetas = np.arange(1, 8, dtype=np.int32)
        distortions = np.empty((7, nh, nw), dtype=np.float64)
        vis_scores = np.empty((7, nh, nw), dtype=np.float64)
        p_tildes = np.empty((7, nh, nw, blk, blk), dtype=np.int32)
        orig_bits_all = np.empty((7, nh, nw, blk, blk), dtype=np.uint8)

        d_exp = d_block.astype(np.int32)[None, None, :, :]
        for idx, theta in enumerate(thetas):
            m = np.where(d_exp == 1, int(theta), int(theta - 1))
            orig_bit = (roi_blocks >> m) & 1
            p_tilde = roi_blocks - (orig_bit << m) + (wm_blocks << m)
            diff = (p_tilde - roi_blocks).astype(np.float64)
            dist = (diff * diff).mean(axis=(2, 3))
            ratio = np.abs(diff) / (self._alpha * jnd_blocks)
            g_val = np.where(
                ratio <= 1.0,
                0.0,
                np.where(ratio >= 10.0, 1.0, np.log10(np.maximum(ratio, 1.0))),
            )

            distortions[idx] = dist
            vis_scores[idx] = g_val.sum(axis=(2, 3))
            p_tildes[idx] = p_tilde
            orig_bits_all[idx] = orig_bit.astype(np.uint8)

        # Eq. (13): OP1 for white blocks (visibility first, min distortion), OP2 for other blocks (min distortion).
        best_theta_idx = np.argmin(distortions, axis=0)
        feasible = vis_scores >= (self._beta * float(blk * blk))

        white_rows, white_cols = np.nonzero(is_white)
        for r_idx, c_idx in zip(white_rows.tolist(), white_cols.tolist()):
            feas = feasible[:, r_idx, c_idx]
            if np.any(feas):
                cand_dist = np.where(feas, distortions[:, r_idx, c_idx], np.inf)
                best_theta_idx[r_idx, c_idx] = int(np.argmin(cand_dist))
            else:
                # Fallback for high beta: pick candidate maximizing visibility, tie-break by lowest distortion.
                max_vis = float(vis_scores[:, r_idx, c_idx].max())
                top_mask = vis_scores[:, r_idx, c_idx] >= (max_vis - 1e-12)
                cand_dist = np.where(top_mask, distortions[:, r_idx, c_idx], np.inf)
                best_theta_idx[r_idx, c_idx] = int(np.argmin(cand_dist))

        rr = np.arange(nh)[:, None]
        cc = np.arange(nw)[None, :]
        chosen_roi = p_tildes[best_theta_idx, rr, cc].transpose(0, 2, 1, 3).reshape(h, w).astype(np.uint8)
        orig_bits = orig_bits_all[best_theta_idx, rr, cc].transpose(0, 2, 1, 3).reshape(h, w).ravel()
        theta_vals = (best_theta_idx + 1).ravel().astype(np.uint8)

        vis_channel = channel.copy()
        vis_channel[x_w : x_w + h, y_w : y_w + w] = chosen_roi

        theta_comp = _ArithmeticCoder.encode_symbols((theta_vals - 1).astype(np.int64), 7)
        b_comp = _ArithmeticCoder.encode_bits_markov1(orig_bits)

        h_bits = max(1, cover_h.bit_length())
        w_bits = max(1, cover_w.bit_length())
        crc = self._recovery_crc16(cover_h, cover_w, x_w, y_w, h, w, theta_vals, orig_bits)

        enc_plain = np.concatenate(
            [
                np.asarray(_int_to_bits(crc, 16), dtype=np.uint8),
                np.asarray(_int_to_bits(len(theta_comp), 24), dtype=np.uint8),
                theta_comp,
                b_comp,
            ]
        )
        key_stream = self._logistic_binary_sequence(len(enc_plain), self._secret_x0, self._secret_lambda)
        enc_xor = (enc_plain ^ key_stream).astype(np.uint8)

        plain_header = np.asarray(
            _int_to_bits(x_w, h_bits)
            + _int_to_bits(y_w, w_bits)
            + _int_to_bits(h, h_bits)
            + _int_to_bits(w, w_bits)
            + _int_to_bits(len(enc_xor), 24),
            dtype=np.uint8,
        )
        full_de = np.concatenate([plain_header, enc_xor])

        raw_bits_count = 2 * h_bits + 2 * w_bits + 3 * len(theta_vals) + len(orig_bits)
        rdh_channel, num_passes = _PairwisePEECoder.embed(vis_channel, full_de)

        return {
            "visible_channel": vis_channel,
            "rdh_channel": rdh_channel,
            "jnd_map": jnd_map,
            "theta_map": (best_theta_idx + 1).astype(np.uint8),
            "raw_bits": raw_bits_count,
            "encoded_bits": int(len(full_de)),
            "rdh_half_passes": num_passes,
        }

    def _recover_channel(
        self, rdh_channel: np.ndarray, *, allow_invalid_key: bool = False
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float | bool]] | None:
        extracted = _PairwisePEECoder.extract(rdh_channel)
        if extracted is None:
            return None
        vis_channel, full_de = extracted
        cover_h, cover_w = vis_channel.shape
        h_bits = max(1, cover_h.bit_length())
        w_bits = max(1, cover_w.bit_length())
        hdr_len = 2 * h_bits + 2 * w_bits + 24
        if len(full_de) < hdr_len:
            return None

        bits_list = full_de.tolist()
        pos = 0
        x_w = _bits_to_int(bits_list[pos : pos + h_bits])
        pos += h_bits
        y_w = _bits_to_int(bits_list[pos : pos + w_bits])
        pos += w_bits
        h = _bits_to_int(bits_list[pos : pos + h_bits])
        pos += h_bits
        w = _bits_to_int(bits_list[pos : pos + w_bits])
        pos += w_bits
        enc_len = _bits_to_int(bits_list[pos : pos + 24])
        pos += 24

        blk = self._block_size
        if (
            h < blk
            or w < blk
            or h % blk != 0
            or w % blk != 0
            or x_w + h > cover_h
            or y_w + w > cover_w
            or len(full_de) < pos + enc_len
        ):
            return None

        enc_xor = full_de[pos : pos + enc_len]
        key_stream = self._logistic_binary_sequence(enc_len, self._secret_x0, self._secret_lambda)
        enc_plain = (enc_xor ^ key_stream).astype(np.uint8)
        if len(enc_plain) < 40:
            return None

        enc_list = enc_plain.tolist()
        crc_stored = _bits_to_int(enc_list[:16])
        theta_comp_len = _bits_to_int(enc_list[16:40])

        nh, nw = h // blk, w // blk
        if 40 + theta_comp_len <= len(enc_plain):
            theta_comp = enc_plain[40 : 40 + theta_comp_len]
            b_comp = enc_plain[40 + theta_comp_len :]
        else:
            theta_comp = enc_plain[40:]
            b_comp = np.empty(0, dtype=np.uint8)

        theta_vals = (_ArithmeticCoder.decode_symbols(theta_comp, nh * nw, 7) + 1).astype(np.uint8)
        orig_bits = _ArithmeticCoder.decode_bits_markov1(b_comp, h * w)

        crc_calc = self._recovery_crc16(cover_h, cover_w, x_w, y_w, h, w, theta_vals, orig_bits)
        key_valid = crc_stored == crc_calc
        if not key_valid and not allow_invalid_key:
            return None

        # Eqs. (15)-(16): Restore original pixels and extract binary watermark bits.
        d_block = self._logistic_binary_sequence(blk * blk, self._secret_x0, self._secret_lambda).reshape(blk, blk)
        theta_grid = theta_vals.reshape(nh, nw)
        m_blocks = np.where(
            d_block[None, None, :, :] == 1,
            theta_grid[:, :, None, None],
            theta_grid[:, :, None, None] - 1,
        )
        m_map = m_blocks.transpose(0, 2, 1, 3).reshape(h, w).astype(np.int32)

        roi_tilde = vis_channel[x_w : x_w + h, y_w : y_w + w].astype(np.int32)
        b_orig = orig_bits.reshape(h, w).astype(np.int32)

        omega = (roi_tilde >> m_map) & 1
        roi_rec = roi_tilde + (b_orig << m_map) - (omega << m_map)

        rec_channel = vis_channel.copy()
        rec_channel[x_w : x_w + h, y_w : y_w + w] = np.clip(roi_rec, 0, 255).astype(np.uint8)
        wm_extracted = (omega * 255).astype(np.uint8)

        info: dict[str, float | bool] = {
            "key_valid": key_valid,
            "x_w": float(x_w),
            "y_w": float(y_w),
            "h": float(h),
            "w": float(w),
            "encoded_bits": float(len(full_de)),
        }
        return rec_channel, wm_extracted, info

    def embed_with_details(
        self,
        media: Image.Image,
        payload: Image.Image | np.ndarray | None = None,
        *,
        target_class: int | None = None,
        roi_box: tuple[int, int, int, int] | None = None,
    ) -> dict:
        """Run full Grad-CAM + JND + Pairwise PEE pipeline and return intermediate artifacts."""
        wm_source = self._default_watermark if payload is None else payload
        if wm_source is None:
            raise ValueError("A binary watermark payload must be provided.")

        roi_info = (
            self.select_roi(media, target_class=target_class)
            if roi_box is None
            else {"roi_box": roi_box}
        )
        x_w, y_w, h, w = roi_info["roi_box"]
        wm_bin = self._prepare_binary_watermark(wm_source, h, w)
        d_block = self._logistic_binary_sequence(
            self._block_size * self._block_size, self._secret_x0, self._secret_lambda
        ).reshape(self._block_size, self._block_size)

        is_gray = media.mode == "L"
        channels = (
            [np.asarray(media, dtype=np.uint8)]
            if is_gray
            else list(np.asarray(media.convert("RGB"), dtype=np.uint8).transpose(2, 0, 1))
        )

        results = [self._embed_channel(ch, wm_bin, (x_w, y_w, h, w), d_block) for ch in channels]
        vis_img = Image.fromarray(
            results[0]["visible_channel"]
            if is_gray
            else np.stack([r["visible_channel"] for r in results], axis=2)
        )
        rdh_img = Image.fromarray(
            results[0]["rdh_channel"]
            if is_gray
            else np.stack([r["rdh_channel"] for r in results], axis=2)
        )

        return {
            "watermarked_image": rdh_img,
            "visible_watermarked_image": vis_img,
            "resized_watermark": Image.fromarray((wm_bin * 255).astype(np.uint8)),
            "roi_info": roi_info,
            "jnd_maps": [r["jnd_map"] for r in results],
            "theta_maps": [r["theta_map"] for r in results],
            "raw_recovery_bits": sum(r["raw_bits"] for r in results),
            "encoded_recovery_bits": sum(r["encoded_bits"] for r in results),
            "rdh_half_passes": [r["rdh_half_passes"] for r in results],
        }

    def embed(
        self,
        media: Image.Image,
        payload: Image.Image | np.ndarray | None = None,
        *,
        target_class: int | None = None,
    ) -> Image.Image:
        """Embed a visible binary watermark and reversible recovery data into ``media``."""
        return self.embed_with_details(media, payload, target_class=target_class)["watermarked_image"]

    def extract_and_recover(
        self, media: Image.Image, *, allow_invalid_key: bool = False
    ) -> tuple[Image.Image | None, Image.Image | None, dict[str, float | bool]]:
        """Extract the binary watermark ``W_E`` and recover the cover image ``I_R``."""
        is_gray = media.mode == "L"
        channels = (
            [np.asarray(media, dtype=np.uint8)]
            if is_gray
            else list(np.asarray(media.convert("RGB"), dtype=np.uint8).transpose(2, 0, 1))
        )

        recovered: list[tuple[np.ndarray, np.ndarray, dict[str, float | bool]]] = []
        for ch in channels:
            out = self._recover_channel(ch, allow_invalid_key=allow_invalid_key)
            if out is None:
                return None, None, {"rdh_valid": False, "key_valid": False}
            recovered.append(out)

        rec_img = Image.fromarray(
            recovered[0][0] if is_gray else np.stack([r[0] for r in recovered], axis=2)
        )
        wm_img = Image.fromarray(recovered[0][1])
        first_info = recovered[0][2]
        summary: dict[str, float | bool] = {
            "rdh_valid": True,
            "key_valid": all(bool(r[2]["key_valid"]) for r in recovered),
            "x_w": float(first_info["x_w"]),
            "y_w": float(first_info["y_w"]),
            "h": float(first_info["h"]),
            "w": float(first_info["w"]),
            "encoded_bits": float(sum(float(r[2]["encoded_bits"]) for r in recovered)),
        }
        return rec_img, wm_img, summary

    def detect(
        self,
        media: Image.Image,
        expected_payload: Image.Image | np.ndarray | None = None,
    ) -> DetectionResult[Image.Image]:
        """Detect reversible watermark presence, extract ``W_E``, and compute recovery metrics."""
        rec_img, wm_img, info = self.extract_and_recover(media, allow_invalid_key=False)
        if rec_img is None or wm_img is None:
            return DetectionResult(
                detected=False,
                payload=None,
                metrics={
                    "rdh_valid": 0.0,
                    "key_valid": 0.0,
                    "watermark_bit_accuracy": 0.0,
                },
            )

        metrics: dict[str, float] = {
            "rdh_valid": 1.0,
            "key_valid": 1.0 if info["key_valid"] else 0.0,
            "roi_x": float(info["x_w"]),
            "roi_y": float(info["y_w"]),
            "roi_h": float(info["h"]),
            "roi_w": float(info["w"]),
            "encoded_bits": float(info["encoded_bits"]),
            "psnr_vs_recovered": self.compute_psnr(rec_img, media),
            "ssim_vs_recovered": self.compute_ssim(rec_img, media),
        }
        if expected_payload is not None:
            h = int(info["h"])
            w = int(info["w"])
            exp_bin = self._prepare_binary_watermark(expected_payload, h, w)
            ext_bin = (np.asarray(wm_img, dtype=np.uint8) >= 128).astype(np.uint8)
            metrics["watermark_bit_accuracy"] = float(np.mean(exp_bin == ext_bin))

        return DetectionResult(
            detected=bool(info["rdh_valid"] and info["key_valid"]),
            payload=wm_img,
            metrics=metrics,
        )

    def recover_original(self, media: Image.Image) -> Image.Image:
        """Losslessly remove the visible watermark and restore the original cover image."""
        rec_img, _, info = self.extract_and_recover(media, allow_invalid_key=False)
        if rec_img is None or not info.get("key_valid", False):
            raise ValueError(
                "Cannot recover original image: valid RDH recovery metadata or secret key not found."
            )
        return rec_img

    @staticmethod
    def compute_psnr(original: Image.Image | np.ndarray, modified: Image.Image | np.ndarray) -> float:
        """Compute PSNR (grayscale) or PSNRc (RGB, Eq. 17) in dB."""
        a = np.asarray(original, dtype=np.float64)
        b = np.asarray(modified, dtype=np.float64)
        mse = float(np.mean((a - b) ** 2))
        if mse <= 0.0:
            return float("inf")
        return float(10.0 * np.log10((255.0 * 255.0) / mse))

    @staticmethod
    def compute_ssim(original: Image.Image | np.ndarray, modified: Image.Image | np.ndarray) -> float:
        """Compute mean structural similarity (SSIM, Wang et al. 2004) with 11x11 Gaussian window."""
        a = np.asarray(original, dtype=np.float64)
        b = np.asarray(modified, dtype=np.float64)
        if a.ndim == 2:
            a = a[..., None]
            b = b[..., None]

        c1 = (0.01 * 255.0) ** 2
        c2 = (0.03 * 255.0) ** 2
        scores: list[float] = []
        for ch in range(a.shape[2]):
            x = a[..., ch]
            y = b[..., ch]
            mu_x = ndimage.gaussian_filter(x, sigma=1.5, truncate=3.5)
            mu_y = ndimage.gaussian_filter(y, sigma=1.5, truncate=3.5)
            mu_x2 = mu_x * mu_x
            mu_y2 = mu_y * mu_y
            mu_xy = mu_x * mu_y

            sigma_x2 = np.maximum(ndimage.gaussian_filter(x * x, sigma=1.5, truncate=3.5) - mu_x2, 0.0)
            sigma_y2 = np.maximum(ndimage.gaussian_filter(y * y, sigma=1.5, truncate=3.5) - mu_y2, 0.0)
            sigma_xy = ndimage.gaussian_filter(x * y, sigma=1.5, truncate=3.5) - mu_xy

            num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
            den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
            ssim_map = num / np.maximum(den, 1e-12)
            scores.append(float(np.mean(ssim_map)))
        return float(np.mean(scores))
