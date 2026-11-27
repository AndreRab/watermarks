from __future__ import annotations

import math
import pickle
import subprocess
import tempfile
import types
import warnings
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from scipy import signal
from scipy.io import wavfile
from scipy.stats import binomtest

from .base_watermark_transformer import BaseWaterMarkTransformer, DetectionResult


class _IgnoredConfig:
    """Placeholder for serialized ``omegaconf`` metadata inside AudioSeal checkpoints."""

    def __setstate__(self, state: object) -> None:
        pass


def _compat_pickle_module() -> types.ModuleType:
    """Build a pickle module stubbing ``omegaconf.*`` so checkpoints load without ``omegaconf``."""
    mod = types.ModuleType("audioseal_compat_pickle")
    for attr in dir(pickle):
        setattr(mod, attr, getattr(pickle, attr))

    class _CompatUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            if module.startswith("omegaconf"):
                return _IgnoredConfig
            return super().find_class(module, name)

    mod.Unpickler = _CompatUnpickler  # type: ignore[attr-defined]
    return mod


def _get_extra_padding_for_conv1d(
    x: torch.Tensor, kernel_size: int, stride: int, padding_total: int = 0
) -> int:
    """Extra right padding needed so the final convolution window covers the end of ``x``."""
    length = x.shape[-1]
    n_frames = (length - kernel_size + padding_total) / stride + 1
    ideal_length = (math.ceil(n_frames) - 1) * stride + (kernel_size - padding_total)
    return int(ideal_length - length)


def _pad1d(
    x: torch.Tensor, paddings: tuple[int, int], mode: str = "constant", value: float = 0.0
) -> torch.Tensor:
    """1D padding handling short tensors safely for reflect mode."""
    length = x.shape[-1]
    padding_left, padding_right = paddings
    if mode == "reflect":
        max_pad = max(padding_left, padding_right)
        extra_pad = 0
        if length <= max_pad:
            extra_pad = max_pad - length + 1
            x = F.pad(x, (0, extra_pad))
        padded = F.pad(x, paddings, mode=mode)
        end = padded.shape[-1] - extra_pad
        return padded[..., :end]
    return F.pad(x, paddings, mode=mode, value=value)


def _unpad1d(x: torch.Tensor, paddings: tuple[int, int]) -> torch.Tensor:
    """Remove ``(padding_left, padding_right)`` samples from the last dimension."""
    padding_left, padding_right = paddings
    end = x.shape[-1] - padding_right
    return x[..., padding_left:end]


class _NormConv1d(nn.Module):
    """Weight-normalized 1D convolution matching AudioCraft/AudioSeal checkpoint layout."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.conv = nn.utils.weight_norm(nn.Conv1d(*args, **kwargs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _NormConvTranspose1d(nn.Module):
    """Weight-normalized transposed 1D convolution matching AudioCraft/AudioSeal layout."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.convtr = nn.utils.weight_norm(nn.ConvTranspose1d(*args, **kwargs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convtr(x)


class _StreamableConv1d(nn.Module):
    """Conv1d with asymmetric EnCodec/SEANet padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        pad_mode: str = "constant",
    ) -> None:
        super().__init__()
        self.pad_mode = pad_mode
        self.conv = _NormConv1d(in_channels, out_channels, kernel_size, stride, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.conv.conv.kernel_size[0]
        stride = self.conv.conv.stride[0]
        dilation = self.conv.conv.dilation[0]
        effective_kernel = (kernel_size - 1) * dilation + 1
        padding_total = effective_kernel - stride
        extra_padding = _get_extra_padding_for_conv1d(x, effective_kernel, stride, padding_total)
        padding_right = padding_total // 2
        padding_left = padding_total - padding_right
        x = _pad1d(x, (padding_left, padding_right + extra_padding), mode=self.pad_mode)
        return self.conv(x)


class _StreamableConvTranspose1d(nn.Module):
    """ConvTranspose1d with asymmetric unpadding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        trim_right_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        self.trim_right_ratio = trim_right_ratio
        self.convtr = _NormConvTranspose1d(in_channels, out_channels, kernel_size, stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.convtr.convtr.kernel_size[0]
        stride = self.convtr.convtr.stride[0]
        padding_total = kernel_size - stride
        padding_right = math.ceil(padding_total * self.trim_right_ratio) if self.trim_right_ratio != 1.0 else padding_total // 2
        padding_left = padding_total - padding_right
        y = self.convtr(x)
        return _unpad1d(y, (padding_left, padding_right))


class _SEANetResnetBlock(nn.Module):
    """Residual unit used inside SEANet encoder and decoder blocks."""

    def __init__(
        self,
        dim: int,
        kernel_sizes: tuple[int, int] = (3, 1),
        dilations: tuple[int, int] = (1, 1),
        pad_mode: str = "constant",
        compress: int = 2,
    ) -> None:
        super().__init__()
        hidden = dim // compress
        layers: list[nn.Module] = []
        for idx, (k, d) in enumerate(zip(kernel_sizes, dilations)):
            in_chs = dim if idx == 0 else hidden
            out_chs = dim if idx == len(kernel_sizes) - 1 else hidden
            layers.append(nn.ELU(alpha=1.0))
            layers.append(_StreamableConv1d(in_chs, out_chs, kernel_size=k, dilation=d, pad_mode=pad_mode))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class _SLSTM(nn.Module):
    """LSTM operating on ``(B, C, T)`` tensors with an outer residual skip connection."""

    def __init__(self, dimension: int, num_layers: int = 2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(dimension, dimension, num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.permute(2, 0, 1)
        y, _ = self.lstm(y)
        return x + y.permute(1, 2, 0)


class _SEANetEncoder(nn.Module):
    """EnCodec/SEANet 1D convolutional + LSTM encoder."""

    def __init__(
        self,
        channels: int = 1,
        dimension: int = 128,
        n_filters: int = 32,
        ratios: tuple[int, ...] = (8, 5, 4, 2),
        n_residual_layers: int = 1,
        kernel_size: int = 7,
        last_kernel_size: int = 7,
        residual_kernel_size: int = 3,
        dilation_base: int = 2,
        pad_mode: str = "constant",
        compress: int = 2,
        lstm: int = 2,
    ) -> None:
        super().__init__()
        self.hop_length = int(np.prod(ratios))
        mult = 1
        layers: list[nn.Module] = [_StreamableConv1d(channels, mult * n_filters, kernel_size, pad_mode=pad_mode)]
        for ratio in reversed(ratios):
            for j in range(n_residual_layers):
                layers.append(
                    _SEANetResnetBlock(
                        mult * n_filters,
                        kernel_sizes=(residual_kernel_size, 1),
                        dilations=(dilation_base**j, 1),
                        pad_mode=pad_mode,
                        compress=compress,
                    )
                )
            layers.append(nn.ELU(alpha=1.0))
            layers.append(
                _StreamableConv1d(
                    mult * n_filters,
                    mult * n_filters * 2,
                    kernel_size=ratio * 2,
                    stride=ratio,
                    pad_mode=pad_mode,
                )
            )
            mult *= 2

        if lstm:
            layers.append(_SLSTM(mult * n_filters, num_layers=lstm))
        layers.append(nn.ELU(alpha=1.0))
        layers.append(_StreamableConv1d(mult * n_filters, dimension, last_kernel_size, pad_mode=pad_mode))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class _SEANetDecoder(nn.Module):
    """Mirrored EnCodec/SEANet transposed-convolution decoder generating watermark waveform."""

    def __init__(
        self,
        channels: int = 1,
        dimension: int = 128,
        n_filters: int = 32,
        ratios: tuple[int, ...] = (8, 5, 4, 2),
        n_residual_layers: int = 1,
        kernel_size: int = 7,
        last_kernel_size: int = 7,
        residual_kernel_size: int = 3,
        dilation_base: int = 2,
        pad_mode: str = "constant",
        compress: int = 2,
        lstm: int = 2,
    ) -> None:
        super().__init__()
        mult = 2 ** len(ratios)
        layers: list[nn.Module] = [_StreamableConv1d(dimension, mult * n_filters, kernel_size, pad_mode=pad_mode)]
        if lstm:
            layers.append(_SLSTM(mult * n_filters, num_layers=lstm))

        for ratio in ratios:
            layers.append(nn.ELU(alpha=1.0))
            layers.append(
                _StreamableConvTranspose1d(
                    mult * n_filters,
                    mult * n_filters // 2,
                    kernel_size=ratio * 2,
                    stride=ratio,
                )
            )
            for j in range(n_residual_layers):
                layers.append(
                    _SEANetResnetBlock(
                        mult * n_filters // 2,
                        kernel_sizes=(residual_kernel_size, 1),
                        dilations=(dilation_base**j, 1),
                        pad_mode=pad_mode,
                        compress=compress,
                    )
                )
            mult //= 2

        layers.append(nn.ELU(alpha=1.0))
        layers.append(_StreamableConv1d(n_filters, channels, last_kernel_size, pad_mode=pad_mode))
        self.model = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.model(z)


class _SEANetEncoderKeepDimension(_SEANetEncoder):
    """Detector backbone: SEANet encoder followed by a transposed conv upsampling back to sample rate."""

    def __init__(self, *args, output_dim: int = 32, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.reverse_convolution = nn.ConvTranspose1d(
            in_channels=kwargs.get("dimension", 128),
            out_channels=output_dim,
            kernel_size=self.hop_length,
            stride=self.hop_length,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_len = x.shape[-1]
        z = super().forward(x)
        y = self.reverse_convolution(z)
        return y[..., :orig_len]


class _MsgProcessor(nn.Module):
    """Learnable bit-to-latent embedding layer from Section 3.3."""

    def __init__(self, nbits: int, hidden_size: int) -> None:
        super().__init__()
        self.nbits = nbits
        self.hidden_size = hidden_size
        self.msg_processor = nn.Embedding(2 * nbits, hidden_size)

    def forward(self, hidden: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        indices = 2 * torch.arange(self.nbits, device=hidden.device)
        indices = indices.unsqueeze(0).expand(msg.shape[0], -1) + msg.long()
        emb = self.msg_processor(indices).sum(dim=1)
        return hidden + emb.unsqueeze(-1)


class AudioSealWM(nn.Module):
    """AudioSeal watermark generator predicting an additive waveform ``delta``."""

    def __init__(self, nbits: int = 16) -> None:
        super().__init__()
        self.encoder = _SEANetEncoder()
        self.msg_processor = _MsgProcessor(nbits=nbits, hidden_size=128) if nbits > 0 else None
        self.decoder = _SEANetDecoder()

    def forward(self, x: torch.Tensor, message: torch.Tensor | None = None, alpha: float = 1.0) -> torch.Tensor:
        return x + alpha * self.get_watermark(x, message=message)

    def get_watermark(self, x: torch.Tensor, message: torch.Tensor | None = None) -> torch.Tensor:
        length = x.shape[-1]
        hidden = self.encoder(x)
        if self.msg_processor is not None and message is not None:
            hidden = self.msg_processor(hidden, message)
        return self.decoder(hidden)[..., :length]


class AudioSealDetector(nn.Module):
    """Single-pass sample-level AudioSeal detector outputting ``(B, 2 + nbits, T)``."""

    def __init__(self, nbits: int = 16, output_dim: int = 32) -> None:
        super().__init__()
        self.nbits = nbits
        self.detector = nn.Sequential(
            _SEANetEncoderKeepDimension(output_dim=output_dim),
            nn.Conv1d(output_dim, 2 + nbits, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.detector(x)


class AudioSealWatermarkTransformer(BaseWaterMarkTransformer):
    """Proactive localized speech watermarking based on AudioSeal (San Roman et al., ICML 2024)."""

    can_embed: ClassVar[bool] = True
    can_generate: ClassVar[bool] = False
    can_recover: ClassVar[bool] = False

    _MODEL_SAMPLE_RATE: ClassVar[int] = 16000

    def __init__(
        self,
        device: str = "cpu",
        sample_rate: int = 16000,
        nbits: int = 16,
        detection_threshold: float = 0.5,
        message_threshold: float = 0.5,
        alpha: float = 1.0,
        model_id: str = "facebook/audioseal",
        generator_filename: str = "generator_base.pth",
        detector_filename: str = "detector_base.pth",
        model_revision: str | None = None,
        default_payload: int | str | list[int] | np.ndarray | torch.Tensor | None = None,
    ) -> None:
        if nbits != 16:
            raise ValueError("Pretrained AudioSeal checkpoints expect nbits=16.")
        self._device = device
        self._sample_rate = int(sample_rate)
        self._nbits = int(nbits)
        self._detection_threshold = float(detection_threshold)
        self._message_threshold = float(message_threshold)
        self._alpha = float(alpha)
        self._model_id = model_id
        self._generator_filename = generator_filename
        self._detector_filename = detector_filename
        self._model_revision = model_revision

        self._generator, self._detector = self._load_models()
        self._expected_bits = (
            self.encode_payload("AS") if default_payload is None else self.encode_payload(default_payload)
        )

    @property
    def watermark(self) -> torch.Tensor:
        """Return the current 16-bit target message tensor."""
        return self._expected_bits.clone()

    def _load_models(self) -> tuple[AudioSealWM, AudioSealDetector]:
        pmod = _compat_pickle_module()
        gen_path = hf_hub_download(
            repo_id=self._model_id, filename=self._generator_filename, revision=self._model_revision
        )
        det_path = hf_hub_download(
            repo_id=self._model_id, filename=self._detector_filename, revision=self._model_revision
        )

        gen_ckpt = torch.load(gen_path, map_location="cpu", weights_only=False, pickle_module=pmod)
        det_ckpt = torch.load(det_path, map_location="cpu", weights_only=False, pickle_module=pmod)

        generator = AudioSealWM(nbits=self._nbits)
        detector = AudioSealDetector(nbits=self._nbits)
        generator.load_state_dict(gen_ckpt.get("model", gen_ckpt), strict=True)
        detector.load_state_dict(det_ckpt.get("model", det_ckpt), strict=True)

        for module in (generator, detector):
            module.to(self._device)
            module.eval().requires_grad_(False)
        return generator, detector

    def encode_payload(
        self, payload: int | str | list[int] | np.ndarray | torch.Tensor
    ) -> torch.Tensor:
        """Convert an int ``[0, 2^16)``, <=2-char string, or 16-bit sequence into ``(16,)`` int64 bits."""
        if isinstance(payload, int) and not isinstance(payload, bool):
            if not (0 <= payload < (1 << self._nbits)):
                raise ValueError(f"Integer payload must be in [0, {1 << self._nbits}), got {payload}.")
            bits = [(payload >> shift) & 1 for shift in range(self._nbits - 1, -1, -1)]
            return torch.tensor(bits, dtype=torch.int64)

        if isinstance(payload, str):
            raw = payload.encode("utf-8")[:2].ljust(2, b"\x00")
            bits = [int(b) for byte in raw for b in format(byte, "08b")]
            return torch.tensor(bits[: self._nbits], dtype=torch.int64)

        arr = (
            payload.detach().cpu().float().flatten().tolist()
            if isinstance(payload, torch.Tensor)
            else np.asarray(payload, dtype=np.float32).flatten().tolist()
        )
        if len(arr) != self._nbits:
            raise ValueError(f"Expected {self._nbits} bits, got {len(arr)}.")
        return torch.tensor([1 if v >= 0.5 else 0 for v in arr], dtype=torch.int64)

    def _to_model_tensor(
        self, media: np.ndarray | torch.Tensor | tuple[np.ndarray | torch.Tensor, int] | str | Path, sample_rate: int | None
    ) -> tuple[torch.Tensor, int, str, int]:
        """Convert input audio to ``(1, 1, T_16k)`` float32 tensor plus metadata for reconstruction."""
        sr = self._sample_rate if sample_rate is None else int(sample_rate)
        if isinstance(media, (str, Path)):
            sr, raw = wavfile.read(str(media))
            arr = self._pcm_to_float(raw)
            kind = "array"
        elif isinstance(media, tuple) and len(media) == 2:
            raw_wav, sr = media
            sr = int(sr)
            arr = (
                raw_wav.detach().cpu().float().numpy()
                if isinstance(raw_wav, torch.Tensor)
                else np.asarray(raw_wav, dtype=np.float32)
            )
            kind = "tuple_tensor" if isinstance(raw_wav, torch.Tensor) else "tuple_array"
        elif isinstance(media, torch.Tensor):
            arr = media.detach().cpu().float().numpy()
            kind = "tensor"
        else:
            arr = np.asarray(media, dtype=np.float32)
            kind = "array"

        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=0 if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1] else 1)
        elif arr.ndim == 3:
            arr = arr[0, 0]
        arr = arr.reshape(-1)
        orig_len = len(arr)

        if sr != self._MODEL_SAMPLE_RATE:
            g = math.gcd(sr, self._MODEL_SAMPLE_RATE)
            arr = signal.resample_poly(arr, self._MODEL_SAMPLE_RATE // g, sr // g).astype(np.float32)

        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(self._device)
        return tensor, sr, kind, orig_len

    @staticmethod
    def _pcm_to_float(raw: np.ndarray) -> np.ndarray:
        if np.issubdtype(raw.dtype, np.integer):
            info = np.iinfo(raw.dtype)
            scale = float(max(abs(info.min), info.max))
            return raw.astype(np.float32) / scale
        return raw.astype(np.float32)

    def _from_model_array(self, arr_16k: np.ndarray, orig_sr: int, orig_len: int, kind: str):
        arr = arr_16k.reshape(-1)
        if orig_sr != self._MODEL_SAMPLE_RATE:
            g = math.gcd(orig_sr, self._MODEL_SAMPLE_RATE)
            arr = signal.resample_poly(arr, orig_sr // g, self._MODEL_SAMPLE_RATE // g).astype(np.float32)
        if len(arr) >= orig_len:
            arr = arr[:orig_len]
        else:
            arr = np.pad(arr, (0, orig_len - len(arr)))
        if kind == "tensor":
            return torch.from_numpy(arr)
        if kind == "tuple_tensor":
            return torch.from_numpy(arr), orig_sr
        if kind == "tuple_array":
            return arr, orig_sr
        return arr

    @torch.inference_mode()
    def get_watermark(
        self,
        media: np.ndarray | torch.Tensor | tuple[np.ndarray | torch.Tensor, int] | str | Path,
        payload: int | str | list[int] | np.ndarray | torch.Tensor | None = None,
        *,
        sample_rate: int | None = None,
    ) -> np.ndarray:
        """Predict the imperceptible additive watermark waveform ``delta``."""
        msg_bits = self._expected_bits if payload is None else self.encode_payload(payload)
        wav_tensor, orig_sr, _, orig_len = self._to_model_tensor(media, sample_rate)
        wm_tensor = self._generator.get_watermark(
            wav_tensor, message=msg_bits.unsqueeze(0).to(self._device)
        )
        wm_16k = wm_tensor[0, 0].detach().cpu().numpy()
        return self._from_model_array(wm_16k, orig_sr, orig_len, "array")

    @torch.inference_mode()
    def embed_with_details(
        self,
        media: np.ndarray | torch.Tensor | tuple[np.ndarray | torch.Tensor, int] | str | Path,
        payload: int | str | list[int] | np.ndarray | torch.Tensor | None = None,
        *,
        sample_rate: int | None = None,
        alpha: float | None = None,
    ) -> dict:
        """Embed a 16-bit AudioSeal watermark and return audio, residual, SI-SNR, and target bits."""
        msg_bits = self._expected_bits if payload is None else self.encode_payload(payload)
        self._expected_bits = msg_bits.clone()
        scale = self._alpha if alpha is None else float(alpha)

        wav_tensor, orig_sr, kind, orig_len = self._to_model_tensor(media, sample_rate)
        wm_tensor = self._generator.get_watermark(
            wav_tensor, message=msg_bits.unsqueeze(0).to(self._device)
        )
        marked_tensor = wav_tensor + scale * wm_tensor

        orig_16k = wav_tensor[0, 0].detach().cpu().numpy()
        wm_16k = (scale * wm_tensor[0, 0]).detach().cpu().numpy()
        marked_16k = marked_tensor[0, 0].detach().cpu().numpy()

        return {
            "watermarked_audio": self._from_model_array(marked_16k, orig_sr, orig_len, kind),
            "watermark": self._from_model_array(wm_16k, orig_sr, orig_len, "array"),
            "watermarked_16k": marked_16k,
            "watermark_16k": wm_16k,
            "original_16k": orig_16k,
            "message": msg_bits.numpy(),
            "si_snr": self.compute_si_snr(orig_16k, marked_16k),
            "sample_rate": orig_sr,
        }

    def embed(
        self,
        media: np.ndarray | torch.Tensor | tuple[np.ndarray | torch.Tensor, int] | str | Path,
        payload: int | str | list[int] | np.ndarray | torch.Tensor | None = None,
        *,
        sample_rate: int | None = None,
        alpha: float | None = None,
    ):
        """Embed the AudioSeal watermark into ``media`` and return the watermarked audio."""
        return self.embed_with_details(media, payload, sample_rate=sample_rate, alpha=alpha)[
            "watermarked_audio"
        ]

    @torch.inference_mode()
    def localize(
        self,
        media: np.ndarray | torch.Tensor | tuple[np.ndarray | torch.Tensor, int] | str | Path,
        *,
        sample_rate: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run single-pass sample-level detection, returning ``(probs, mask, decoded_bits, bit_probs)``."""
        wav_tensor, _, _, _ = self._to_model_tensor(media, sample_rate)
        logits = self._detector(wav_tensor)
        sample_probs = torch.softmax(logits[:, :2, :], dim=1)[0, 1].detach().cpu().numpy()
        mask = sample_probs > self._detection_threshold

        msg_probs_t = torch.sigmoid(logits[:, 2:, :])[0].detach().cpu().numpy()  # (16, T)
        if np.any(mask):
            bit_probs = msg_probs_t[:, mask].mean(axis=1)
        else:
            bit_probs = msg_probs_t.mean(axis=1)
        decoded_bits = (bit_probs >= self._message_threshold).astype(np.int64)
        return sample_probs, mask, decoded_bits, bit_probs

    def detect(
        self,
        media: np.ndarray | torch.Tensor | tuple[np.ndarray | torch.Tensor, int] | str | Path,
        expected_payload: int | str | list[int] | np.ndarray | torch.Tensor | None = None,
        *,
        sample_rate: int | None = None,
    ) -> DetectionResult[np.ndarray]:
        """Detect clip-level & localized AudioSeal watermarks and decode the 16-bit payload."""
        sample_probs, mask, decoded_bits, bit_probs = self.localize(media, sample_rate=sample_rate)
        det_prob = float(np.mean(sample_probs))
        detected = det_prob > self._detection_threshold

        target_bits = (
            self._expected_bits if expected_payload is None else self.encode_payload(expected_payload)
        ).numpy()
        matches = int(np.sum(decoded_bits == target_bits))
        bit_acc = float(matches / self._nbits)
        p_val = float(binomtest(matches, n=self._nbits, p=0.5, alternative="greater").pvalue)

        metrics: dict[str, float] = {
            "detection_probability": det_prob,
            "localized_fraction": float(np.mean(mask)),
            "max_sample_probability": float(np.max(sample_probs)),
            "bit_accuracy": bit_acc,
            "hamming_distance": float(self._nbits - matches),
            "mean_bit_confidence": float(np.mean(2.0 * np.abs(bit_probs - 0.5))),
            "p_value": p_val,
            "neg_log10_p": float(-np.log10(max(p_val, 1e-300))),
        }
        return DetectionResult(detected=detected, payload=decoded_bits, metrics=metrics)

    def attribute(
        self,
        media: np.ndarray | torch.Tensor | tuple[np.ndarray | torch.Tensor, int] | str | Path,
        candidates: dict[str, int | str | list[int] | np.ndarray | torch.Tensor],
        *,
        sample_rate: int | None = None,
    ) -> tuple[str | None, int, dict[str, float]]:
        """Attribute a watermarked clip to the closest candidate ID by Hamming distance (Section 3.5)."""
        res = self.detect(media, sample_rate=sample_rate)
        if not res.detected or res.payload is None or not candidates:
            return None, self._nbits, res.metrics

        best_name: str | None = None
        best_dist = self._nbits + 1
        for name, cand_payload in candidates.items():
            cand_bits = self.encode_payload(cand_payload).numpy()
            dist = int(np.sum(res.payload != cand_bits))
            if dist < best_dist:
                best_dist = dist
                best_name = name
        return best_name, best_dist, res.metrics

    def apply_perturbation(
        self, audio: np.ndarray, kind: str, *, sample_rate: int = 16000, seed: int = 0
    ) -> np.ndarray:
        """Apply realistic audio edits from Section 5.2 / Appendix D.2 to a 1D waveform."""
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        rng = np.random.default_rng(seed)

        if kind == "bandpass":
            sos = signal.butter(4, [500.0, 5000.0], btype="bandpass", fs=sample_rate, output="sos")
            return signal.sosfiltfilt(sos, x).astype(np.float32)
        if kind == "lowpass":
            sos = signal.butter(6, 1500.0, btype="lowpass", fs=sample_rate, output="sos")
            return signal.sosfiltfilt(sos, x).astype(np.float32)
        if kind == "highpass":
            sos = signal.butter(6, 1500.0, btype="highpass", fs=sample_rate, output="sos")
            return signal.sosfiltfilt(sos, x).astype(np.float32)
        if kind == "boost":
            return (x * 5.0).astype(np.float32)
        if kind == "duck":
            return (x * 0.1).astype(np.float32)
        if kind == "echo":
            delay = int(0.3 * sample_rate)
            out = x.copy()
            if delay < len(x):
                out[delay:] += 0.5 * x[: len(x) - delay]
            return out.astype(np.float32)
        if kind == "white":
            return (x + rng.normal(0.0, 0.004, size=x.shape)).astype(np.float32)
        if kind == "pink":
            white = rng.normal(0.0, 1.0, size=x.shape)
            # Paul Kellet's pink noise filter approximation
            b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
            a = [1.0, -2.494956002, 2.017265875, -0.522189400]
            pink = signal.lfilter(b, a, white)
            pink = pink / max(float(np.std(pink)), 1e-8) * 0.004
            return (x + pink).astype(np.float32)
        if kind == "smooth":
            kernel = np.ones(9, dtype=np.float32) / 9.0
            return np.convolve(x, kernel, mode="same").astype(np.float32)
        if kind == "resample":
            up = signal.resample_poly(x, 2, 1)  # 16k -> 32k
            return signal.resample_poly(up, 1, 2).astype(np.float32)  # 32k -> 16k
        if kind == "speed":
            with tempfile.TemporaryDirectory() as tmpdir:
                wav_in = Path(tmpdir) / "in.wav"
                wav_out = Path(tmpdir) / "out.wav"
                pcm = np.clip(x * 32767.0, -32768, 32767).astype(np.int16)
                wavfile.write(str(wav_in), sample_rate, pcm)
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_in), "-af", "atempo=1.25", str(wav_out)],
                    check=True,
                )
                _, dec = wavfile.read(str(wav_out))
                return self._pcm_to_float(dec)
        if kind == "mp3":
            with tempfile.TemporaryDirectory() as tmpdir:
                wav_in = Path(tmpdir) / "in.wav"
                mp3_mid = Path(tmpdir) / "mid.mp3"
                wav_out = Path(tmpdir) / "out.wav"
                pcm = np.clip(x * 32767.0, -32768, 32767).astype(np.int16)
                wavfile.write(str(wav_in), sample_rate, pcm)
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_in), "-b:a", "32k", str(mp3_mid)],
                    check=True,
                )
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3_mid), "-ar", str(sample_rate), str(wav_out)],
                    check=True,
                )
                _, dec = wavfile.read(str(wav_out))
                return self._pcm_to_float(dec)[: len(x)]
        raise ValueError(f"Unsupported audio perturbation kind: {kind}")

    @staticmethod
    def compute_si_snr(original: np.ndarray, watermarked: np.ndarray) -> float:
        """Compute Scale-Invariant Signal-to-Noise Ratio (dB, Section 4)."""
        s = np.asarray(original, dtype=np.float64).reshape(-1)
        sw = np.asarray(watermarked, dtype=np.float64).reshape(-1)
        s_energy = float(np.dot(s, s))
        if s_energy <= 1e-12:
            return 0.0
        alpha = float(np.dot(s, sw)) / s_energy
        target = alpha * s
        noise = target - sw
        noise_energy = float(np.dot(noise, noise))
        if noise_energy <= 1e-15:
            return float("inf")
        return float(10.0 * np.log10(np.dot(target, target) / noise_energy))

    @staticmethod
    def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
        """Compute Intersection over Union for sample-level watermark localization (Section 5.3)."""
        p = np.asarray(pred_mask, dtype=bool).reshape(-1)
        g = np.asarray(gt_mask, dtype=bool).reshape(-1)
        union = int(np.sum(p | g))
        if union == 0:
            return 1.0
        return float(np.sum(p & g) / union)
