import hashlib
import math
import struct
from collections.abc import Sequence

import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from transformers import LogitsProcessor, PreTrainedModel, PreTrainedTokenizerBase

from .base_watermark_transformer import DetectionResult
from .llm_watermark import LLMWatermarkTransformer


class _SemanticGreenlistLogitsProcessor(LogitsProcessor):
    def __init__(
        self, labels: np.ndarray, gammas: Sequence[float], deltas: Sequence[float], key: bytes
    ):
        self.key = key
        self.deltas = deltas
        _, self.cluster_ids = np.unique(labels, return_inverse=True)
        self.clusters = tuple(
            np.flatnonzero(self.cluster_ids == cluster)
            for cluster in range(int(self.cluster_ids.max()) + 1)
        )
        self.quotas = tuple(
            tuple(math.floor(gamma * len(tokens) + 0.5) for tokens in self.clusters)
            for gamma in gammas
        )

    def sample(self, lag: int, context: int, cluster: int, key: bytes) -> np.ndarray:
        tokens = self.clusters[cluster]
        quota = self.quotas[lag - 1][cluster]
        if quota == 0:
            return tokens[:0]
        if quota == len(tokens):
            return tokens
        seed = hashlib.blake2b(
            struct.pack(">QQQ", lag, context, cluster), key=key,
            digest_size=16, person=b"semantic-wm-v1",
        ).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(seed, "big")))
        return rng.choice(tokens, size=quota, replace=False)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if scores.shape[-1] != len(self.cluster_ids):
            raise ValueError("Logits and cluster labels must use the same vocabulary.")
        scores = scores.clone()
        available_lags = min(input_ids.shape[-1], len(self.deltas))
        for row, history in enumerate(input_ids[:, -available_lags:].tolist()):
            for lag, delta in enumerate(self.deltas[:available_lags], start=1):
                green = np.concatenate([
                    self.sample(lag, history[-lag], cluster, self.key)
                    for cluster in range(len(self.clusters))
                ])
                scores[row, torch.as_tensor(green, device=scores.device)] += delta
        return scores


class SemanticLLMWatermarkTransformer(LLMWatermarkTransformer):
    """Multi-lag watermark with stratified green lists and a random-key detector."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        model: PreTrainedModel | None = None,
        *,
        vocab_size: int | None = None,
        token_embeddings: torch.Tensor | np.ndarray | None = None,
        cluster_labels: Sequence[int] | np.ndarray | None = None,
        n_clusters: int = 16,
        cluster_seed: int = 0,
        watermark_key: int,
        max_lag: int = 3,
        gamma: float = 0.5,
        delta: float = 2.0,
        gamma_decay: float = 0.25,
        delta_decay: float = 0.5,
        alpha: float = 0.01,
        calibration_keys: int = 199,
        calibration_seed: int = 0,
    ):
        if not isinstance(watermark_key, int) or not 0 <= watermark_key < 2**128:
            raise ValueError("watermark_key must be an unsigned 128-bit integer.")
        if not isinstance(max_lag, int) or max_lag < 1:
            raise ValueError("max_lag must be a positive integer.")
        if not 0 < gamma < 1 or not 0 < alpha < 1:
            raise ValueError("gamma and alpha must be between zero and one.")
        if not all(math.isfinite(value) and value >= 0 for value in (gamma_decay, delta_decay)):
            raise ValueError("Decay rates must be finite and nonnegative.")
        if not math.isfinite(delta) or delta <= 0:
            raise ValueError("delta must be finite and positive.")
        if not isinstance(calibration_keys, int) or calibration_keys < 0:
            raise ValueError("calibration_keys must be a nonnegative integer.")
        if calibration_keys and 1 / (calibration_keys + 1) > alpha:
            raise ValueError("Too few calibration keys to reach the requested alpha.")
        if cluster_labels is not None and token_embeddings is not None:
            raise ValueError("Provide either cluster_labels or token_embeddings.")

        if model is not None:
            model_vocab_size = model.get_output_embeddings().weight.shape[0]
            if vocab_size is not None and vocab_size != model_vocab_size:
                raise ValueError("vocab_size must match the model output head.")
            vocab_size = model_vocab_size
        elif vocab_size is None:
            vocab_size = len(tokenizer)
        if cluster_labels is None:
            if token_embeddings is None:
                if model is None:
                    raise ValueError("Provide a model, token embeddings, or saved cluster labels.")
                token_embeddings = model.get_input_embeddings().weight
            if isinstance(token_embeddings, torch.Tensor):
                token_embeddings = token_embeddings.detach().to(device="cpu", dtype=torch.float32).numpy()
            embeddings = np.asarray(token_embeddings, dtype=np.float32)
            if embeddings.ndim != 2 or embeddings.shape[0] != vocab_size or not embeddings.shape[1]:
                raise ValueError("Expected one embedding vector per vocabulary token.")
            if not np.isfinite(embeddings).all() or not 1 <= n_clusters <= vocab_size:
                raise ValueError("Expected finite embeddings and a valid cluster count.")
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            normalized = embeddings / np.where(norms > 0, norms, 1)
            _, cluster_labels = kmeans2(normalized, n_clusters, minit="++", seed=cluster_seed)
        labels = np.asarray(cluster_labels)
        if vocab_size < 1 or labels.shape != (vocab_size,) or labels.dtype.kind not in "iu":
            raise ValueError("Expected one integer cluster label per vocabulary token.")

        self._tokenizer = tokenizer
        self._model = model
        gammas = [gamma * math.exp(-gamma_decay * offset) for offset in range(max_lag)]
        deltas = [delta * math.exp(-delta_decay * offset) for offset in range(max_lag)]
        self._processor = _SemanticGreenlistLogitsProcessor(
            labels, gammas, deltas, watermark_key.to_bytes(16, "big")
        )
        self._alpha = alpha
        self._calibration_keys = calibration_keys
        self._calibration_seed = calibration_seed

    @property
    def cluster_labels(self) -> np.ndarray:
        """Return the effective vocabulary partition for reuse by a detector."""
        return self._processor.cluster_ids.copy()

    def generate(
        self, request: str, with_watermark: bool = True, *, max_new_tokens: int = 200
    ) -> tuple[str, list[int]]:
        if self._model is None:
            raise ValueError("A model is required for generation.")
        return super().generate(request, with_watermark, max_new_tokens=max_new_tokens)

    def detect(self, media: str | Sequence[int]) -> DetectionResult[None]:
        """Test unique lag/context/token triples using exact null moments per stratum."""
        if isinstance(media, str):
            tokens = self._tokenizer.encode(media, add_special_tokens=False)
        else:
            tokens = list(media)
        processor = self._processor
        if any(
            not isinstance(token, (int, np.integer)) or not 0 <= token < len(processor.cluster_ids)
            for token in tokens
        ):
            raise ValueError("Token IDs must be integers within the vocabulary.")

        groups: dict[tuple[int, int, int], set[int]] = {}
        for lag in range(1, min(len(processor.deltas) + 1, len(tokens))):
            for context, token in zip(tokens, tokens[lag:]):
                cluster = int(processor.cluster_ids[token])
                groups.setdefault((lag, context, cluster), set()).add(token)
        queries = {group: np.array(sorted(targets)) for group, targets in sorted(groups.items())}
        mean_terms = []
        variance_terms = []
        for (lag, _, cluster), targets in queries.items():
            size = len(processor.clusters[cluster])
            count = len(targets)
            probability = processor.quotas[lag - 1][cluster] / size
            weight = processor.deltas[lag - 1]
            mean_terms.append(weight * count * probability)
            if size > 1:
                variance_terms.append(
                    weight**2 * count * probability * (1 - probability) * (size - count) / (size - 1)
                )
        mean = math.fsum(mean_terms)
        variance = math.fsum(variance_terms)
        metrics = {
            "tokens_scored": float(sum(map(len, queries.values()))),
            "null_mean": mean,
            "null_variance": variance,
        }
        if variance == 0:
            return DetectionResult(detected=False, metrics={**metrics, "z_score": 0.0, "p_value": 1.0})

        def score(key: bytes) -> float:
            return math.fsum(
                processor.deltas[lag - 1]
                * np.isin(targets, processor.sample(lag, context, cluster, key)).sum()
                for (lag, context, cluster), targets in queries.items()
            )

        observed = score(processor.key)
        z_score = (observed - mean) / math.sqrt(variance)
        metrics.update(weighted_green_score=observed, z_score=z_score)
        if self._calibration_keys:
            rng = np.random.default_rng(self._calibration_seed)
            exceedances = sum(
                score(rng.bytes(16)) >= observed for _ in range(self._calibration_keys)
            )
            p_value = (1 + exceedances) / (1 + self._calibration_keys)
            metrics["calibration_keys"] = float(self._calibration_keys)
        else:
            p_value = 0.5 * math.erfc(z_score / math.sqrt(2))
        return DetectionResult(detected=p_value <= self._alpha, metrics={**metrics, "p_value": p_value})
