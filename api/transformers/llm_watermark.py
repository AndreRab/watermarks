import math
from collections.abc import Sequence
from typing import ClassVar

import torch
from transformers import (
    LogitsProcessor,
    LogitsProcessorList,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from .base_watermark_transformer import BaseWaterMarkTransformer, DetectionResult


class _GreenlistLogitsProcessor(LogitsProcessor):
    def __init__(self, vocab_size: int, greenlist_size: int, delta: float, key: int):
        self.vocab_size = vocab_size
        self.greenlist_size = greenlist_size
        self.delta = delta
        self.key = key

    def greenlist(self, previous_token: int) -> torch.Tensor:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.key * previous_token % (2**64 - 1))
        return torch.randperm(self.vocab_size, generator=generator, device="cpu")[:self.greenlist_size]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        scores = scores.clone()
        for row, previous_token in enumerate(input_ids[:, -1].tolist()):
            scores[row, self.greenlist(previous_token).to(scores.device)] += self.delta
        return scores


class LLMWatermarkTransformer(BaseWaterMarkTransformer[str | Sequence[int], None, str]):
    can_generate: ClassVar[bool] = True

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        model: PreTrainedModel | None = None,
        *,
        vocab_size: int | None = None,
        watermark_key: int = 15485863,
        gamma: float = 0.5,
        delta: float = 2.0,
        z_threshold: float = 4.0,
    ):
        model_vocab_size = model.get_output_embeddings().weight.shape[0] if model is not None else None
        if vocab_size is None:
            vocab_size = model_vocab_size if model_vocab_size is not None else len(tokenizer)
        greenlist_size = int(gamma * vocab_size)

        self._tokenizer = tokenizer
        self._model = model
        self._processor = _GreenlistLogitsProcessor(vocab_size, greenlist_size, delta, watermark_key)
        self._gamma = greenlist_size / vocab_size
        self._z_threshold = z_threshold

    def generate(
        self, request: str, with_watermark: bool = True, *, max_new_tokens: int = 200
    ) -> tuple[str, list[int]]:
        inputs = self._tokenizer(request, return_tensors="pt").to(self._model.device)
        prompt_length = inputs.input_ids.shape[-1]
        output = self._model.generate(
            **inputs,
            do_sample=True,
            max_new_tokens=max_new_tokens,
            return_dict_in_generate=False,
            logits_processor=LogitsProcessorList([self._processor]) if with_watermark else None,
        )
        token_ids = output[0, prompt_length:].tolist()
        return self._tokenizer.decode(token_ids, skip_special_tokens=True), token_ids

    def detect(self, media: str | Sequence[int]) -> DetectionResult[None]:
        token_ids = self._tokenizer.encode(media, add_special_tokens=False) if isinstance(media, str) else list(media)
        
        pairs = set(zip(token_ids, token_ids[1:]))
        pairs_by_context: dict[int, list[int]] = {}
        for previous_token, token in pairs:
            pairs_by_context.setdefault(previous_token, []).append(token)

        green_count = 0
        for previous_token, tokens in pairs_by_context.items():
            greenlist = self._processor.greenlist(previous_token)
            green_count += int(torch.isin(torch.tensor(tokens), greenlist).sum())

        count = len(pairs)
        if count == 0:
            return DetectionResult(detected=False, metrics={"tokens_scored": 0})
        z_score = (green_count - self._gamma * count) / math.sqrt(count * self._gamma * (1 - self._gamma))
        return DetectionResult(
            detected=z_score > self._z_threshold,
            metrics={
                "tokens_scored": count,
                "green_tokens": green_count,
                "green_fraction": green_count / count,
                "z_score": z_score,
                "p_value": 0.5 * math.erfc(z_score / math.sqrt(2)),
            },
        )
