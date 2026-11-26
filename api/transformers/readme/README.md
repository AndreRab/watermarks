# `GradCamJndPeeWatermarkTransformer` Documentation

Reference implementation of **Qu et al. (2021)**, *"A Novel Improved Reversible Visible Image Watermarking Algorithm Based on Grad-CAM and JND"* (*Security and Communication Networks*, Article ID 6652897), located in [`api/transformers/gradcam_jnd_pee_watermark.py`](../gradcam_jnd_pee_watermark.py).

## 1. Pipeline Overview

1. **Subject Localization & ROI Selection**: A pretrained VGG-16 network generates a Grad-CAM saliency map ($L^c$) for the predicted (or specified) ImageNet class. Quantizing the map with the `jet` colormap, binarizing its red channel with Otsu's threshold (while preserving the dark-red core), and taking the centroid of the largest 8-connected component places a square ROI $(x_w, y_w, h, w)$ over the primary subject.
2. **Perceptual Masking (JND)**: Wu et al. (2017) Enhanced JND estimates per-pixel visibility thresholds $T_{\mathrm{JND}}$ from background luminance adaptation ($L_A$), Sobel gradient contrast ($L_c$), and $7 \times 7$ orientation-diversity pattern complexity ($C_p$).
3. **Chaotic Bit-Plane Embedding**: Both ROI and resized binary watermark $W$ are partitioned into non-overlapping `block_size x block_size` ($l \times l$) blocks. A logistic map sequence (`secret_x0`, `secret_lambda`) generates the per-pixel bit-plane offset $d_{i,j} \in \{0, 1\}$. Each block chooses $\theta_k \in \{1, \dots, 7\}$ minimizing distortion—subject to the JND visibility threshold for all-white blocks (`OP1`) and unconstrained for all other blocks (`OP2`).
4. **Compression, Encryption & RDH**: Optimal $\theta_k$ values and substituted original pixel bits $B$ are compressed via adaptive 32-bit integer arithmetic coding, protected with a 16-bit CRC, XOR-encrypted using the logistic map sequence, and reversibly embedded into the visibly watermarked image $I_w$ via multi-pass Pairwise Prediction-Error Expansion (Ou et al., 2013) to produce $I'_w$.
5. **Blind Watermark Extraction & Lossless Recovery**: Reversing Pairwise PEE restores $I_w$ and the encrypted metadata; decrypting with the matching secret key validates the CRC, extracts the binary watermark $W_E$, and restores every pixel of the original image $I_R$ losslessly.

---

## 2. Module-Level Helpers

| Function | Description |
| --- | --- |
| `_int_to_bits(val, width)` | Converts non-negative integer `val` to a big-endian list of `width` `0/1` bits. |
| `_bits_to_int(bits)` | Converts a big-endian list of `0/1` bits back into an integer. |

---

## 3. Classes and Methods Reference

### `_VGG16(nn.Module)`
Pure-PyTorch VGG-16 classifier compatible with `timm/vgg16.tv_in1k` checkpoints.

| Symbol | Description |
| --- | --- |
| `_CFG` | Layer specification for the 13 convolutional layers and 5 max-pooling layers (`"M"`). |
| `__init__(num_classes=1000)` | Builds `self.features`, `self.avgpool` (`AdaptiveAvgPool2d((7, 7))`), and `self.classifier` (3 FC layers). |
| `forward(x)` | Returns `(logits, activations)` where `activations` are the rectified `conv5_3` feature maps (`features[:30](x)`). |

### `_ArithmeticCoder`
Exact 32-bit integer adaptive arithmetic coder avoiding floating-point precision drift.

| Symbol | Description |
| --- | --- |
| `_TOP`, `_HALF`, `_QUARTER`, `_THREE_QUARTERS`, `_MAX_TOTAL` | 32-bit interval bounds (`0xFFFFFFFF`, `2^31`, `2^30`, `3*2^30`) and cumulative frequency rescaling cap (`16384`). |
| `_renormalize_encode(low, high, underflow, out)` | Performs E1/E2 bit emission and E3 underflow scaling during encoding. |
| `_flush_encode(low, underflow, out)` | Emits final disambiguating bits and pending `underflow` bits at stream end. |
| `_init_decode_value(bit_list)` | Reads the initial 32-bit code register `value` from `bit_list` (zero-padded past EOF). |
| `_renormalize_decode(low, high, value, bit_list, bit_pos)` | Mirrors encoder E1/E2/E3 shifts while shifting subsequent input bits into `value`. |
| `encode_symbols(symbols, num_symbols)` | Adaptive order-0 arithmetic encoder for alphabets of size `num_symbols` (used for $\Theta - 1$ with `num_symbols=7` and RDH location maps with `num_symbols=2`). |
| `decode_symbols(bits, count, num_symbols)` | Decodes `count` symbols from `bits` matching `encode_symbols`. |
| `encode_bits_markov1(bits)` | 2-context adaptive binary arithmetic encoder conditioned on the previous bit `ctx` (used for original bit plane $B$). |
| `decode_bits_markov1(encoded, count)` | Decodes `count` bits compressed with `encode_bits_markov1`. |

### `_PairwisePEECoder`
Multi-pass Pairwise Prediction-Error Expansion RDH (Ou et al., *IEEE TIP* 2013) operating on a single 2D `uint8` channel.

| Symbol | Description |
| --- | --- |
| `_MAGIC`, `_FIXED_HEADER_BITS`, `_PASS_HEADER_BITS` | Border header magic (`0x514A`), fixed header length (`48` bits: magic + pass count + payload length), and per-pass record length (`48` bits: `end_pair` + `chunk_len`). |
| `_border_coords(h, w)` | Returns outer 1-pixel perimeter `(rows, cols)` completely disjoint from rhombus neighbors of interior `[2..h-3] x [2..w-3]` pixels. |
| `_paired_coords(h, w, parity)` | Returns adjacent same-parity interior pixel pairs `((r1, c1), (r2, c2))` for `parity in {0, 1}`. |
| `_rhombus_predict_and_complexity(work, r, c)` | Computes 4-neighbor rhombus prediction `(n+s+w+e)>>2` and local complexity `rho` from pairwise neighbor differences. |
| `embed(channel, payload_bits)` | Saves reserved border LSBs, runs up to 10 alternating Cross/Dot half-passes with 0/255 location-map pre-processing, complexity sorting, and 4-quadrant 2D PEH expansion, then writes the auxiliary header into border LSBs. Returns `(stego_channel, num_passes)`. |
| `extract(channel)` | Validates `_MAGIC` and header bounds, reverses each half-pass in reverse order, decompresses location maps to restore `0/255` pixels, restores original border LSBs, and returns `(restored_channel, payload_bits)` or `None`. |

### `GradCamJndPeeWatermarkTransformer(BaseWaterMarkTransformer)`
Main watermarking transformer (`can_embed=True`, `can_generate=False`, `can_recover=True`).

| Method | Description |
| --- | --- |
| `__init__(...)` | Validates hyperparameters (`ratio`, `block_size`, `secret_x0`, `secret_lambda`) and optionally preloads VGG-16 (`lazy_load_vgg=False`). |
| `_ensure_vgg()` | Downloads (or loads from cache) `model.safetensors`, remaps `timm` keys (`pre_logits.fc1/fc2`, `head.fc`) to `_VGG16` `classifier.*`, and freezes parameters in eval mode. |
| `_logistic_binary_sequence(length, x0, lam)` | Generates chaotic `{0, 1}` sequence via Eqs. (6)–(7): `argsort(x_0..x_{n-1}) mod 2`. |
| `_otsu_threshold(gray_u8)` | Computes Otsu's optimal threshold on a `uint8` array, averaging tied peak-variance bins. |
| `_roi_from_heatmap(heatmap)` | Min-max normalizes `heatmap`, maps to `jet`, binarizes the R channel (preserving `norm_hm >= 0.875` and filling holes), labels 8-connected components, finds the largest component centroid $(x_o, y_o)$, and computes square ROI `(x_w, y_w, h, w)` via Eqs. (3)–(5). |
| `select_roi(media, target_class=None)` | Runs VGG-16 + Grad-CAM (Eqs. 1–2) on `media` and returns ROI geometry, centroid, bounding box, heatmaps, binary mask, and `predicted_class`. |
| `compute_jnd(channel)` | Computes Wu et al. (2017) pixel-wise JND threshold map $T_{\mathrm{JND}}$ from luminance adaptation and pattern complexity. |
| `_prepare_binary_watermark(payload, target_h, target_w)` | Converts PIL image or NumPy array to grayscale, resizes (`NEAREST`) to `(target_h, target_w)`, and thresholds at `128` into `{0, 1}` `uint8`. |
| `_recovery_crc16(...)` | Computes 16-bit CRC over cover size modulo 256, ROI coordinates, $\Theta$, and $B$ for secret-key verification. |
| `_embed_channel(channel, wm_bin, roi_box, d_block)` | Executes block classification (Eq. 9), candidate bit-plane search across $\theta \in \{1..7\}$ (Eqs. 10–14), arithmetic compression, logistic XOR encryption, and Pairwise PEE RDH on one 2D channel. |
| `_recover_channel(rdh_channel, allow_invalid_key=False)` | Reverses Pairwise PEE, decrypts and decodes $\Theta$ and $B$, checks CRC (`allow_invalid_key=True` allows visualizing wrong-key corruption), and recovers pixels and watermark bits via Eqs. (15)–(16). |
| `embed_with_details(media, payload=None, target_class=None, roi_box=None)` | Full pipeline for `"L"` or `"RGB"` images returning $I'_w$, $I_w$, resized watermark, ROI metadata, JND maps, $\Theta$ maps, bit counts, and RDH pass counts. |
| `embed(media, payload=None, target_class=None)` | Convenience wrapper returning the reversible watermarked image $I'_w$. |
| `extract_and_recover(media, allow_invalid_key=False)` | Extracts watermark $W_E$ and recovers cover image $I_R$ across grayscale or RGB channels, returning `(rec_img, wm_img, summary)`. |
| `detect(media, expected_payload=None)` | Blind watermark detection returning `DetectionResult(detected, payload=W_E, metrics)` without raising on unmarked/tampered images. |
| `recover_original(media)` | Losslessly removes the watermark and returns $I_R$, raising `ValueError` if RDH data or the secret key is invalid. |
| `compute_psnr(original, modified)` | Computes grayscale PSNR or color $\mathrm{PSNR}_c$ (Eq. 17) in dB. |
| `compute_ssim(original, modified)` | Computes mean SSIM (Wang et al., 2004) with a Gaussian window (`sigma=1.5`). |

---

## 4. Variables Glossary

### Configuration & Secret Key Parameters
| Variable | Paper Symbol | Meaning |
| --- | --- | --- |
| `ratio` / `_ratio` | $r$ | Cover-to-watermark size ratio (larger $r$ produces a smaller watermark; Eq. 3). |
| `block_size` / `_block_size` / `blk` | $l$ | Side length of non-overlapping square blocks ($l = 3 \implies 3 \times 3$ blocks). |
| `alpha` / `_alpha` | $\alpha$ | Fine JND scaling factor controlling perceptual visibility threshold in OP1 (Eq. 14). |
| `beta` / `_beta` | $\beta$ | Coarse block visibility fraction required for white blocks in OP1 (Eq. 13). |
| `secret_x0` / `_secret_x0` | $x_0$ | Logistic map initial state in $(0, 1)$ used as part of the secret key (Eq. 6). |
| `secret_lambda` / `_secret_lambda` | $\lambda$ | Logistic map chaotic control parameter in $(3.99, 4.0)$ (Eq. 6). |
| `device` / `_device` | — | PyTorch execution device for VGG-16 (`"cpu"`, `"cuda"`, `"mps"`). |
| `model_id`, `model_filename`, `model_revision` | — | Hugging Face Hub repository, safetensors filename, and revision for VGG-16 weights. |
| `default_watermark` | $W$ | Optional fallback binary watermark used when `payload=None`. |
| `lazy_load_vgg` | — | If `True`, defers loading VGG-16 weights until `select_roi` or `embed*` is called. |

### Grad-CAM & ROI Selection Variables
| Variable | Paper Symbol | Meaning |
| --- | --- | --- |
| `activations` | $A^k$ | Rectified `conv5_3` feature maps $(1, 512, 14, 14)$ from VGG-16. |
| `grads` | $\partial y^c / \partial A^k_{i,j}$ | Backpropagated gradient of class score `logits[0, cls_idx]` wrt `activations`. |
| `weights` | $\alpha_k^c$ | Global-average-pooled channel importance weights (Eq. 1). |
| `cam`, `norm_hm` | $L^c_{\mathrm{Grad-CAM}}$ | Upsampled, min-max normalized saliency heatmap in $[0, 1]$ (Eq. 2). |
| `jet_rgb`, `r_chan_u8` | — | `jet`-colormapped RGB heatmap and its `uint8` red channel used for ROI binarization. |
| `thresh`, `binary_r` | — | Otsu threshold and hole-filled binary mask of salient regions. |
| `largest_component` | — | Boolean mask of the largest 8-connected component in `binary_r`. |
| `x_o`, `y_o` (`roi_center`) | $(x_o, y_o)$ | Geometric centroid `(row, col)` of `largest_component`. |
| `component_bbox` | — | Tight bounding box `(r_min, c_min, r_max, c_max)` of `largest_component`. |
| `h`, `w` | $h, w$ | Square watermark/ROI height and width (multiple of $2l$; Eq. 3). |
| `x_w`, `y_w` (`roi_box`) | $(x_w, y_w)$ | Clamped top-left `(row, col)` coordinate of the ROI `(x_w, y_w, h, w)` (Eqs. 4–5). |

### JND & Watermark Embedding / Recovery Variables
| Variable | Paper Symbol | Meaning |
| --- | --- | --- |
| `bg_lum`, `lum_adapt` | $B, L_A$ | $5 \times 5$-filtered local background luminance and Weber/luminance adaptation threshold. |
| `gx`, `gy`, `grad_mag` | $L_c$ | Normalized Sobel gradients and gradient magnitude (local luminance contrast). |
| `orientation`, `pattern_complexity` | $\phi, C_p$ | Gradient orientation angle and count of distinct active orientation bins (out of 30) in a $7 \times 7$ window. |
| `contrast_mask`, `pattern_mask`, `jnd` | $T_{\mathrm{JND}}$ | Contrast masking, pattern-complexity-modulated masking, and final NAMM JND map. |
| `d_block` | $d_{i,j}$ | `blk x blk` binary `{0, 1}` matrix selecting bit plane $\theta$ (`1`) vs $\theta - 1$ (`0`). |
| `is_white` | $t$ | Block type flag: `True` ($t=1$) when all $l^2$ watermark pixels in the block equal `1` (Eq. 9). |
| `theta`, `theta_vals` | $\theta_k, \Theta$ | Selected bit-plane index $\theta_k \in \{1..7\}$ per block (Eq. 13). |
| `m`, `m_map` | $m$ | Effective modified bit position ($\theta_k$ or $\theta_k - 1$) per pixel. |
| `p_tilde`, `vis_channel` | $\tilde{p}_{i,j}, I_w$ | Watermarked pixel values and visibly watermarked image before RDH (Eq. 10). |
| `distortions`, `vis_scores` | $D_{R_k}(\theta), \sum g(\cdot)$ | Per-block MSE distortion (Eq. 12) and JND-normalized visibility score (Eq. 14). |
| `orig_bits`, `b_orig` | $b_{i,j}(\theta_k), B$ | Original bit values from the overwritten planes saved for lossless recovery. |
| `theta_comp`, `b_comp` | — | Arithmetic-coded bitstreams for $\Theta - 1$ and $B$. |
| `crc`, `enc_xor`, `full_de` | $D_e$ | 16-bit integrity CRC, logistic-XOR encrypted payload, and unencrypted ROI header + `enc_xor`. |
| `omega`, `wm_extracted` | $\omega_{x,y}, W_E$ | Extracted binary watermark bit and reconstructed `uint8` watermark image (Eq. 16). |
| `roi_rec`, `rec_channel` | $I_R$ | Losslessly restored ROI and full recovered cover channel (Eq. 15). |

### Pairwise PEE RDH Variables
| Variable | Meaning |
| --- | --- |
| `work` | Working `int32` channel array modified in-place during embedding/extraction. |
| `b_rows`, `b_cols`, `border_reserve`, `orig_border_lsbs` | Outer 1-pixel perimeter coordinates, number of reserved LSBs (`48 + 48 * max_half_passes`), and saved original border LSBs prepended to the RDH payload. |
| `parity`, `r1, c1, r2, c2` | Checkerboard pass parity (`0` = Cross, `1` = Dot) and paired interior pixel coordinates. |
| `pred1/2`, `rho1/2`, `order` | Rhombus pixel predictions, local complexities $\rho$, and ascending complexity sort order. |
| `e1, e2`, `a1, a2`, `u1, u2` | Prediction errors, non-negative folded magnitudes (`e` if $\ge 0$ else $-1-e$), and expanded/shifted stego prediction errors. |
| `lm_bits`, `lm_comp` | Location map tracking boundary pixels `0 -> 1` and `255 -> 254` (`1`) vs native `1`/`254` (`0`), arithmetic-coded per pass. |
| `end_pair`, `chunk_len` | Number of pixel pairs processed and number of `rdh_stream` bits carried in a half-pass. |

---

## 5. Minimal Usage Example

```python
from PIL import Image
from api.transformers import GradCamJndPeeWatermarkTransformer

transformer = GradCamJndPeeWatermarkTransformer(
    ratio=2,
    block_size=3,
    alpha=0.6,
    beta=0.5,
    secret_x0=0.4,
    secret_lambda=3.991,
    device="cpu",
)

cover = Image.open("notebooks/gradcam_jnd_images/paper/wood_rabbit.png").convert("RGB")
watermark = Image.open("notebooks/gradcam_jnd_images/paper/deer_watermark.png").convert("L")

watermarked = transformer.embed(cover, watermark)
result = transformer.detect(watermarked, expected_payload=watermark)
recovered = transformer.recover_original(watermarked)
```
