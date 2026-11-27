# `AudioSealWatermarkTransformer` Documentation

Reference implementation of **San Roman et al. (ICML 2024)**, *"Proactive Detection of Voice Cloning with Localized Watermarking"*, located in [`api/transformers/audioseal_watermark.py`](../audioseal_watermark.py).

## 1. Pipeline Overview

1. **Audio Standardization & Resampling**: Accepts NumPy arrays, PyTorch tensors, `(audio, sample_rate)` tuples, or `.wav` file paths; converts integer PCM samples to `float32` in $[-1, 1]$, averages multi-channel audio down to mono, and applies polyphase resampling (`scipy.signal.resample_poly`) to AudioSeal's fixed internal model rate of `16000` Hz (`_MODEL_SAMPLE_RATE`).
2. **Generator Latent Encoding & Message Conditioning (`AudioSealWM`)**: A SEANet/EnCodec 1D encoder (`_SEANetEncoder` with strided downsampling ratios `(8, 5, 4, 2)` -> `hop_length=320` and a 2-layer residual `_SLSTM`) maps waveform `x` to a `128`-channel latent sequence. When a `nbits`-bit message is provided (16 bits), `_MsgProcessor` looks up learned bit embeddings in `nn.Embedding(2 * nbits, 128)`, sums them across bit positions, and adds them across all time steps. A mirrored transposed-convolution decoder (`_SEANetDecoder`) predicts an additive perturbation waveform $\delta = G(s, b)$.
3. **Additive Embedding**: The watermarked signal is formed as $s_w = s + \alpha \delta$ (default $\alpha = 1.0$), resampled back to `orig_sr` when needed, trimmed or zero-padded to `orig_len`, and returned in the caller's original container type (`ndarray`, `Tensor`, or `(audio, sr)` tuple).
4. **Single-Pass Sample-Level Detection & Localization (`AudioSealDetector`)**: `_SEANetEncoderKeepDimension` encodes the audio with the SEANet encoder and upsamples back to the input sample resolution via `nn.ConvTranspose1d(128, 32, kernel_size=320, stride=320)`, trimmed to `orig_len`. A `1x1` `nn.Conv1d(32, 2 + nbits, kernel_size=1)` head outputs per-sample logits `(B, 18, T)`: channels `0:2` yield `sample_probs` via `softmax` (`> detection_threshold` gives boolean `mask`), while channels `2:` yield per-sample bit probabilities via `sigmoid`, averaged over detected samples (or all samples if none exceed threshold).
5. **Clip-Level Decision, Significance Testing & Attribution**: Clip probability `det_prob` is the temporal mean of `sample_probs`, compared against `detection_threshold`; decoded bits are compared against `target_bits` to compute `bit_accuracy`, `hamming_distance`, and exact one-sided binomial `p_value` (`scipy.stats.binomtest`). `attribute()` identifies the closest candidate watermark key in a registry by minimum Hamming distance (Section 3.5).

---

## 2. Module-Level Helpers

| Symbol | Description |
| --- | --- |
| `_IgnoredConfig` | Dummy class with a no-op `__setstate__` used as a placeholder when unpickling serialized `omegaconf` metadata (`xp.cfg`) stored inside official AudioSeal checkpoints. |
| `_compat_pickle_module()` | Builds a dynamically populated `types.ModuleType` whose custom `pickle.Unpickler` (`_CompatUnpickler`) redirects any `omegaconf.*` class lookup to `_IgnoredConfig` so `torch.load` succeeds without installing `omegaconf`. |
| `_get_extra_padding_for_conv1d(x, kernel_size, stride, padding_total=0)` | Computes additional right-side padding samples needed so the final 1D convolution window covers the end of `x` across integer frames (`ceil(n_frames)`). |
| `_pad1d(x, paddings, mode="constant", value=0.0)` | Applies 1D left/right padding `(padding_left, padding_right)`; safely pre-pads short inputs when `mode == "reflect"` so `F.pad` does not fail, then crops excess pre-padding. |
| `_unpad1d(x, paddings)` | Slices off `(padding_left, padding_right)` samples from the last dimension of `x`. |

---

## 3. Classes and Methods Reference

### SEANet Convolution & Sequence Building Blocks

| Class / Method | Description |
| --- | --- |
| `_NormConv1d(nn.Module)` | Wraps `nn.Conv1d` with legacy `nn.utils.weight_norm` (`weight_g` / `weight_v`) under attribute `self.conv` to match official AudioCraft/AudioSeal checkpoints. |
| `_NormConvTranspose1d(nn.Module)` | Wraps `nn.ConvTranspose1d` with legacy `nn.utils.weight_norm` under attribute `self.convtr`. |
| `_StreamableConv1d(nn.Module)` | Causal/asymmetric padded 1D convolution wrapping `_NormConv1d`; computes `effective_kernel = (kernel_size - 1) * dilation + 1`, splits `padding_total`, adds `_get_extra_padding_for_conv1d`, pads with `_pad1d(..., mode=pad_mode)`, and applies `self.conv`. |
| `_StreamableConvTranspose1d(nn.Module)` | Upsampling transposed convolution wrapping `_NormConvTranspose1d`; computes `padding_total = kernel_size - stride`, splits asymmetric right/left trim via `trim_right_ratio` (default `1.0` uses symmetric `padding_total // 2` as in checkpoint config), and unpads with `_unpad1d`. |
| `_SEANetResnetBlock(nn.Module)` | Residual unit (`x + self.block(x)`) consisting of two `nn.ELU(alpha=1.0)` + `_StreamableConv1d` pairs reducing channels to `dim // compress` (default `compress=2`) with `kernel_sizes=(3, 1)` and `dilations=(1, 1)` by default. |
| `_SLSTM(nn.Module)` | Multi-layer `nn.LSTM(dimension, dimension, num_layers)` (default `num_layers=2`) operating on `(B, C, T)` tensors via `(T, B, C)` permutation with an outer residual skip connection `x + y`. |

### `_SEANetEncoder(nn.Module)`
EnCodec/SEANet 1D convolutional + LSTM encoder (`channels=1`, `dimension=128`, `n_filters=32`, `ratios=(8, 5, 4, 2)`, `n_residual_layers=1`, `kernel_size=7`, `last_kernel_size=7`, `residual_kernel_size=3`, `dilation_base=2`, `pad_mode="constant"`, `compress=2`, `lstm=2`).

| Symbol | Description |
| --- | --- |
| `self.hop_length` | Product of `ratios` (`8 * 5 * 4 * 2 = 320` samples per latent frame, i.e., 50 Hz at 16 kHz). |
| `__init__(...)` | Builds stem conv (`1 -> 32`), downsampling stages iterating `reversed(ratios)` (`2, 4, 5, 8`) each with `_SEANetResnetBlock` + `ELU` + strided `_StreamableConv1d` doubling channels up to `512`, optional `_SLSTM`, and final projection to `dimension=128`. |
| `forward(x)` | Passes `(B, 1, T)` audio through `self.model` (`nn.Sequential`), returning `(B, 128, ceil(T / 320))` latent features. |

### `_SEANetDecoder(nn.Module)`
Mirrored EnCodec/SEANet transposed-convolution decoder generating the watermark waveform (`channels=1`, `dimension=128`, `n_filters=32`, `ratios=(8, 5, 4, 2)`, `n_residual_layers=1`, `kernel_size=7`, `last_kernel_size=7`, `residual_kernel_size=3`, `dilation_base=2`, `pad_mode="constant"`, `compress=2`, `lstm=2`).

| Symbol | Description |
| --- | --- |
| `__init__(...)` | Starts at `mult = 2 ** len(ratios)` (`16 * 32 = 512` channels), applies stem `_StreamableConv1d` + optional `_SLSTM`, then iterates `ratios` (`8, 5, 4, 2`) with `ELU` + `_StreamableConvTranspose1d` + `_SEANetResnetBlock` halving channels back to `32`, ending in `ELU` + `_StreamableConv1d(32, 1, 7)`. |
| `forward(z)` | Decodes latent `(B, 128, L)` back into time-domain residual waveform `(B, 1, T')`. |

### `_SEANetEncoderKeepDimension(_SEANetEncoder)`
Detector backbone preserving input sample count `orig_len`.

| Symbol | Description |
| --- | --- |
| `__init__(*args, output_dim=32, **kwargs)` | Initializes base `_SEANetEncoder` and attaches `self.reverse_convolution = nn.ConvTranspose1d(128, output_dim, kernel_size=320, stride=320)`. |
| `forward(x)` | Encodes `x` with `super().forward(x)`, upsamples back to sample rate via `self.reverse_convolution(z)`, and crops to `y[..., :orig_len]`. |

### `_MsgProcessor(nn.Module)`
Learnable bit-to-latent embedding layer from Section 3.3 of the paper.

| Symbol | Description |
| --- | --- |
| `__init__(nbits, hidden_size)` | Creates `self.msg_processor = nn.Embedding(2 * nbits, hidden_size)` storing separate vectors for bit value `0` (`2*i`) and `1` (`2*i + 1`) at each bit index `i`. |
| `forward(hidden, msg)` | Maps binary `(B, nbits)` tensor `msg` to embedding indices `2 * arange(nbits) + msg.long()`, sums the `nbits` vectors along `dim=1`, and broadcasts-adds the resulting `(B, hidden_size, 1)` vector to `hidden`. |

### `AudioSealWM(nn.Module)`
AudioSeal watermark generator predicting an additive waveform `delta`.

| Symbol | Description |
| --- | --- |
| `__init__(nbits=16)` | Instantiates `self.encoder` (`_SEANetEncoder`), `self.msg_processor` (`_MsgProcessor(nbits, 128)` when `nbits > 0`), and `self.decoder` (`_SEANetDecoder`). |
| `get_watermark(x, message=None)` | Encodes `x`, adds `message` embedding in latent space if present, decodes, and trims output to `x.shape[-1]`. |
| `forward(x, message=None, alpha=1.0)` | Returns `x + alpha * self.get_watermark(x, message=message)`. |

### `AudioSealDetector(nn.Module)`
Single-pass sample-level AudioSeal detector outputting `(B, 2 + nbits, T)`.

| Symbol | Description |
| --- | --- |
| `__init__(nbits=16, output_dim=32)` | Builds `self.detector = nn.Sequential(_SEANetEncoderKeepDimension(output_dim=output_dim), nn.Conv1d(output_dim, 2 + nbits, kernel_size=1))`. |
| `forward(x)` | Returns raw per-sample logits `(B, 2 + nbits, T)` for binary detection (channels `0:2`) and payload bit decoding (channels `2:`). |

### `AudioSealWatermarkTransformer(BaseWaterMarkTransformer)`
Main AudioSeal transformer inheriting from [`BaseWaterMarkTransformer`](../base_watermark_transformer.py) (`can_embed=True`, `can_generate=False`, `can_recover=False`, `_MODEL_SAMPLE_RATE=16000`).

| Method / Property | Description |
| --- | --- |
| `__init__(...)` | Validates `nbits == 16`, stores thresholds/checkpoint settings, downloads/loads `_generator` and `_detector` via `_load_models()`, and sets `_expected_bits` from `default_payload` (default `"AS"`). |
| `watermark` (property) | Returns a cloned copy of the current `(16,)` `torch.int64` target payload tensor `_expected_bits`. |
| `_load_models()` | Downloads `generator_base.pth` and `detector_base.pth` from Hugging Face Hub (`facebook/audioseal`), loads checkpoints on CPU using `_compat_pickle_module()`, restores `state_dict` (`strict=True`), moves models to `self._device`, and sets eval + frozen mode. |
| `encode_payload(payload)` | Converts an integer in `[0, 2^16)`, a `<= 2`-byte UTF-8 string (zero-padded right), or a 16-element tensor/array/list (thresholded at `0.5`) into a `(16,)` `torch.int64` binary tensor. |
| `_to_model_tensor(media, sample_rate)` | Normalizes WAV paths, `(audio, sr)` tuples, tensors, or NumPy arrays to mono `float32`, resamples from `sr` to `16000` Hz if needed, and returns `(tensor_1_1_T, orig_sr, kind, orig_len)`. |
| `_pcm_to_float(raw)` | Scales integer PCM arrays by `max(abs(info.min), info.max)` to `float32`, or casts float arrays directly to `float32`. |
| `_from_model_array(arr_16k, orig_sr, orig_len, kind)` | Resamples 16 kHz output back to `orig_sr` if needed, crops/zero-pads to `orig_len`, and restores container type (`"tensor"`, `"tuple_tensor"`, `"tuple_array"`, or NumPy array). |
| `get_watermark(media, payload=None, *, sample_rate=None)` | Computes and returns only the imperceptible additive perturbation waveform $\delta$ (at input sample rate/length) using `_expected_bits` or `payload`. |
| `embed_with_details(media, payload=None, *, sample_rate=None, alpha=None)` | Updates `_expected_bits`, runs generator inference, computes `marked = wav + scale * wm`, and returns a dict with `watermarked_audio`, `watermark`, `watermarked_16k`, `watermark_16k`, `original_16k`, `message`, `si_snr`, and `sample_rate`. |
| `embed(media, payload=None, *, sample_rate=None, alpha=None)` | Convenience wrapper returning `embed_with_details(...)["watermarked_audio"]`. |
| `localize(media, *, sample_rate=None)` | Runs `_detector` once and returns `(sample_probs, mask, decoded_bits, bit_probs)` at 16 kHz sample resolution; averages message bit probabilities over `mask` (falling back to all samples if `mask` is empty). |
| `detect(media, expected_payload=None, *, sample_rate=None)` | Aggregates `localize()` outputs into clip-level `detected = mean(sample_probs) > detection_threshold` and returns `DetectionResult(detected, payload=decoded_bits, metrics=...)` with `bit_accuracy`, `hamming_distance`, confidence, localization stats, and binomial `p_value`. |
| `attribute(media, candidates, *, sample_rate=None)` | Detects the clip and, if `detected` is `True`, matches `res.payload` against each candidate key in `candidates` by minimum Hamming distance, returning `(best_name, best_dist, res.metrics)`. |
| `apply_perturbation(audio, kind, *, sample_rate=16000, seed=0)` | Applies one of 12 realistic audio edits (`bandpass`, `lowpass`, `highpass`, `boost`, `duck`, `echo`, `white`, `pink`, `smooth`, `resample`, `speed`, `mp3`) to a 1D waveform. |
| `compute_si_snr(original, watermarked)` | Computes Scale-Invariant Signal-to-Noise Ratio (dB) as $10 \log_{10}(\|\alpha s\|^2 / \|\alpha s - s_w\|^2)$ with $\alpha = \langle s, s_w \rangle / \|s\|^2$ (Section 4). |
| `compute_iou(pred_mask, gt_mask)` | Computes Intersection over Union $\lvert P \cap G \rvert / \lvert P \cup G \rvert$ for sample-level localization evaluation (`1.0` when both masks are empty; Section 5.3). |

---

## 4. Variables Glossary

### Configuration & Checkpoint Parameters
| Variable | Paper Symbol | Meaning |
| --- | --- | --- |
| `device` / `_device` | — | PyTorch execution device (`"cpu"`, `"cuda"`, `"mps"`). |
| `sample_rate` / `_sample_rate` | $f_s$ | Default input sampling rate (Hz) assumed when raw arrays/tensors without a tuple rate are passed (default `16000`). |
| `_MODEL_SAMPLE_RATE` | $f_s = 16\text{ kHz}$ | Native sampling rate required by pretrained AudioSeal checkpoints (`16000`). |
| `nbits` / `_nbits` | $K$ | Number of embedded payload bits (must be `16` for official checkpoints). |
| `detection_threshold` / `_detection_threshold` | $\tau_{\text{det}}$ | Probability threshold (`0.5`) applied to sample probabilities and mean clip probability. |
| `message_threshold` / `_message_threshold` | — | Probability threshold (`0.5`) binarizing decoded payload probabilities `bit_probs`. |
| `alpha` / `_alpha` | $\alpha$ | Watermark residual scaling factor in $s_w = s + \alpha \delta$ (default `1.0`). |
| `model_id` / `_model_id` | — | Hugging Face Hub repository ID (`"facebook/audioseal"`). |
| `generator_filename`, `detector_filename`, `model_revision` | — | Checkpoint filenames (`"generator_base.pth"`, `"detector_base.pth"`) and optional Hub revision. |
| `default_payload` / `_expected_bits` | $b$ | Default target message (`"AS"` if omitted) stored as a `(16,)` `torch.int64` binary tensor. |
| `_generator`, `_detector` | $G, D$ | Frozen `AudioSealWM` and `AudioSealDetector` modules loaded in eval mode. |

### SEANet Architecture & Padding Variables
| Variable | Meaning |
| --- | --- |
| `channels`, `dimension`, `n_filters` | Audio channel count (`1`), bottleneck latent channels (`128`), and base conv width (`32`). |
| `ratios`, `hop_length` | Downsampling/upsampling stride schedule `(8, 5, 4, 2)` and total temporal factor `320`. |
| `n_residual_layers`, `kernel_size`, `last_kernel_size`, `residual_kernel_size` | Residual blocks per stage (`1`), stem conv kernel (`7`), projection kernel (`7`), and resnet block kernel (`3`). |
| `dilation_base`, `pad_mode`, `compress`, `lstm` | Dilation growth base (`2`), padding mode (`"constant"`), bottleneck compression ratio (`2`), and LSTM layer count (`2`). |
| `trim_right_ratio`, `output_dim` | Asymmetric transposed-conv unpadding factor (`1.0`) and upsampled detector feature width (`32`). |
| `effective_kernel`, `padding_total`, `extra_padding`, `padding_left`, `padding_right` | Effective dilated receptive field and exact asymmetric padding/unpadding sample counts for `_StreamableConv1d` / `_StreamableConvTranspose1d`. |
| `hidden`, `indices`, `emb` | Encoder latent tensor `(B, 128, L)`, `2 * i + b_i` lookup indices, and summed bit embedding `(B, 128)` added to `hidden`. |

### Audio Conversion, Embedding, Localization & Attribution Variables
| Variable | Paper Symbol | Meaning |
| --- | --- | --- |
| `orig_sr`, `orig_len`, `kind` | — | Original sampling rate, original mono sample count, and input container type used to reconstruct matching output format. |
| `wav_tensor` | $s$ | Input waveform standardized to 16 kHz mono tensor `(1, 1, T_16k)`. |
| `msg_bits` | $b$ | `(16,)` binary payload tensor encoded for embedding. |
| `wm_tensor`, `marked_tensor` | $\delta, s_w$ | Predicted additive perturbation tensor and marked waveform `wav_tensor + scale * wm_tensor`. |
| `orig_16k`, `wm_16k`, `marked_16k` | $s, \alpha\delta, s_w$ | Detached 1D 16 kHz NumPy arrays returned inside `embed_with_details()`. |
| `logits` | $D(s)$ | Raw detector output `(1, 18, T_16k)`: `[:, :2, :]` detection logits and `[:, 2:, :]` message bit logits. |
| `sample_probs`, `mask` | $p_t$ | Per-sample watermark presence probability `softmax(logits[:, :2, :], dim=1)[0, 1]` and boolean localization mask `sample_probs > _detection_threshold`. |
| `msg_probs_t`, `bit_probs`, `decoded_bits` | $\hat{b}$ | Per-sample bit probabilities `(16, T_16k)`, masked (or full) temporal mean `(16,)`, and thresholded hard bits. |
| `det_prob`, `detected` | $D(s), \hat{y}$ | Clip-mean probability `mean(sample_probs)` and boolean detection decision. |
| `target_bits`, `matches`, `bit_acc`, `p_val` | $b, \text{acc}, p$ | Expected 16-bit target, matching bit count, bit accuracy `matches / 16`, and one-sided binomial test $p$-value ($H_0: p = 0.5$). |
| `metrics` | — | Dict returned inside `DetectionResult` containing `detection_probability`, `localized_fraction`, `max_sample_probability`, `bit_accuracy`, `hamming_distance`, `mean_bit_confidence`, `p_value`, and `neg_log10_p`. |
| `best_name`, `best_dist` | — | Candidate key ID with smallest Hamming distance to `res.payload` in `attribute()` (`None, 16` if undetected or `candidates` is empty). |

### Audio Perturbations & Evaluation Metrics Variables
| Kind / Symbol | Parameters / Definition |
| --- | --- |
| `"bandpass"` | Zero-phase 4th-order Butterworth bandpass filter `[500.0, 5000.0]` Hz (`signal.butter` + `sosfiltfilt`). |
| `"lowpass"` / `"highpass"` | Zero-phase 6th-order Butterworth lowpass or highpass filter at cutoff `1500.0` Hz. |
| `"boost"` / `"duck"` | Linear amplitude scaling by `5.0x` or `0.1x`. |
| `"echo"` | Adds `0.5 * x` delayed by `0.3 * sample_rate` samples. |
| `"white"` | Additive zero-mean Gaussian noise with standard deviation `0.004`. |
| `"pink"` | Additive Paul Kellet IIR-filtered pink noise normalized to standard deviation `0.004`. |
| `"smooth"` | 9-tap uniform moving-average convolution (`np.ones(9) / 9.0`, `mode="same"`). |
| `"resample"` | Polyphase upsample `16 kHz -> 32 kHz` (`(2, 1)`) followed by downsample `32 kHz -> 16 kHz` (`(1, 2)`). |
| `"speed"` | Time-stretching via `ffmpeg -af atempo=1.25` (1.25x speed). |
| `"mp3"` | Lossy MP3 transcoding round-trip via `ffmpeg -b:a 32k` decoded back to `sample_rate` and sliced to `len(x)`. |
| `s`, `sw`, `s_energy`, `alpha`, `target`, `noise`, `noise_energy` | Signals and energy terms used in `compute_si_snr()` (Section 4). |
| `p`, `g`, `union` | Boolean flattened masks and union count in `compute_iou()` (Section 5.3). |

---

## 5. Minimal Usage Example

```python
from api.transformers import AudioSealWatermarkTransformer

transformer = AudioSealWatermarkTransformer(device="cpu", alpha=1.0)

watermarked = transformer.embed("notebooks/audioseal_samples/ljspeech.wav", payload="AS")
result = transformer.detect((watermarked, 16000), expected_payload="AS")
sample_probs, mask, decoded_bits, bit_probs = transformer.localize((watermarked, 16000))

candidates = {f"model_{i:03d}": i for i in range(100)}
candidates["model_as"] = "AS"
owner, hamming_dist, _ = transformer.attribute((watermarked, 16000), candidates)
```
