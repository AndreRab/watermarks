import base64
import logging
import math
import os
from functools import cache
from io import BytesIO
from pathlib import Path
from struct import error as StructError
from threading import Lock
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="Watermarks")
logger = logging.getLogger(__name__)
inference_lock = Lock()
MAX_FILE_BYTES = 24 * 1024 * 1024


class Method(BaseModel):
    id: str
    name: str
    media: Literal["text", "audio", "image"]
    action: Literal["generate", "embed"]
    description: str
    payload: Literal["logo", "stamp", "audio_id"] | None = None
    keyed: bool = False


METHODS = {
    method.id: method for method in (
        Method(id="llm", name="LLM Watermark", media="text", action="generate",
               description="Continues your prompt with a statistical watermark."),
        Method(id="semantic-llm", name="Semantic LLM", media="text", action="generate",
               description="Generates text with a watermark based on token clusters."),
        Method(id="audioseal", name="AudioSeal", media="audio", action="embed",
               description="Embeds a watermark with a 16-bit ID in a WAV file.",
               payload="audio_id"),
        Method(id="stegastamp", name="StegaStamp", media="image", action="embed",
               description="Hides a short message in an image.",
               payload="stamp"),
        Method(id="gradcam-jnd", name="Grad-CAM JND", media="image", action="embed",
               description="Embeds a visible logo and stores data for restoring the original image.",
               payload="logo", keyed=True),
        Method(id="gradcam-jnd-pee", name="Grad-CAM JND · PEE", media="image", action="embed",
               description="Embeds a visible logo using reversible PEE coding.",
               payload="logo"),
        Method(id="tree-ring", name="Tree-Ring", media="image", action="generate",
               description="Generates an image from a prompt with a watermark in the initial noise."),
    )
}


@cache
def text_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = os.getenv("WATERMARK_TEXT_MODEL", "Qwen/Qwen3-0.6B")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).eval()
    model.generation_config.no_repeat_ngram_size = 4
    return tokenizer, model.to(os.getenv("WATERMARK_DEVICE", "cpu"))


@cache
def load_transformer(method_id: str):
    from api import transformers as methods

    device = os.getenv("WATERMARK_DEVICE", "cpu")
    match method_id:
        case "llm":
            return methods.LLMWatermarkTransformer(*text_model())
        case "semantic-llm":
            return methods.SemanticLLMWatermarkTransformer(*text_model(), watermark_key=15485863)
        case "audioseal":
            return methods.AudioSealWatermarkTransformer(device=device, default_payload=16723)
        case "stegastamp":
            return methods.StegaStampWatermarkTransformer(device=device)
        case "gradcam-jnd-pee":
            return methods.GradCamJndPeeWatermarkTransformer(device=device)
        case "tree-ring":
            import torch
            from api.transformers.tree_ring_watermark import TreeRingWatermarkTransformer

            return TreeRingWatermarkTransformer(
                seed=2026, watermark_seed=999, device=device,
                model_dtype=torch.float32 if device == "cpu" else torch.float16,
                model_id="sd2-community/stable-diffusion-2-1-base",
                model_revision="4e63672c03103b6c636b8fb4119ba982469b2955",
            )
    raise ValueError(f"Unknown method: {method_id}")


@cache
def gradcam_model():
    from api.transformers.gradcam_jnd_watermark import VGG16GradCAM

    return VGG16GradCAM(device=os.getenv("WATERMARK_DEVICE", "cpu"))


def read_file(file: UploadFile | None) -> bytes:
    if file is None:
        raise HTTPException(422, "Upload a file.")
    data = file.file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, "The file exceeds 24 MiB.")
    return data


def read_image(file: UploadFile | None):
    from PIL import Image, ImageOps

    data = read_file(file)
    try:
        with Image.open(BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as image:
            if image.width * image.height > 4_000_000:
                raise HTTPException(422, "The image must be 4 megapixels or smaller.")
            image = ImageOps.exif_transpose(image)
            return image.convert("L" if image.mode == "L" else "RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Upload a valid PNG, JPEG, or WebP image.") from exc


def read_audio(file: UploadFile | None):
    import numpy as np
    from scipy.io import wavfile

    data = read_file(file)
    try:
        rate, samples = wavfile.read(BytesIO(data))
    except (OSError, ValueError, EOFError, StructError) as exc:
        raise HTTPException(422, "Upload a valid WAV file.") from exc

    if not 8000 <= rate <= 192000 or not rate // 10 <= len(samples) <= rate * 30:
        raise HTTPException(422, "Upload a WAV file that is 0.1–30 seconds long with a sample rate of 8–192 kHz.")
    if samples.ndim == 2 and samples.shape[1] > 2:
        raise HTTPException(422, "Upload a mono or stereo WAV file.")
    if samples.dtype.kind in "iu":
        unsigned = samples.dtype.kind == "u"
        scale = 2 ** (samples.dtype.itemsize * 8 - 1)
        samples = samples.astype(np.float32) / scale
        if unsigned:
            samples -= 1
    else:
        samples = samples.astype(np.float32)
    if not np.isfinite(samples).all():
        raise HTTPException(422, "The WAV file contains invalid samples.")
    return samples.clip(-1, 1), rate


def png(image) -> bytes:
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def download(data: bytes, mime: str, filename: str) -> Response:
    return Response(data, media_type=mime, headers={
        "Content-Disposition": f'attachment; filename="{filename}"',
    })


def detect(transformer, method: Method, media, payload):
    if method.payload in {"stamp", "audio_id"}:
        result = transformer.detect(media, expected_payload=payload)
    else:
        result = transformer.detect(media)

    if isinstance(result, tuple):
        stats, _ = result
        metrics = dict(stats)
        detected = metrics.pop("detected")
        decoded = metrics.pop("decoded_payload", None)
    else:
        detected, decoded, metrics = result.detected, result.payload, result.metrics

    if not detected:
        decoded = None
    if decoded is not None and method.payload == "logo":
        decoded = {"image": "data:image/png;base64," + base64.b64encode(png(decoded)).decode()}
    elif decoded is not None and method.media == "audio":
        bits = "".join(str(int(bit)) for bit in decoded)
        decoded = {"bits": bits, "id": int(bits, 2)}
    metrics = {
        name: value if not isinstance(value, float) or math.isfinite(value) else None
        for name, value in metrics.items()
    }
    return {"detected": bool(detected), "payload": decoded, "metrics": metrics}


@app.get("/api/methods")
def list_methods() -> list[Method]:
    return list(METHODS.values())


@app.post("/api/methods/{method_id}/{action}")
def process(
    method_id: str,
    action: Literal["embed", "generate", "detect"],
    text: Annotated[str, Form(max_length=4000)] = "",
    file: Annotated[UploadFile | None, File()] = None,
    logo: Annotated[UploadFile | None, File()] = None,
    payload: Annotated[str | None, Form(max_length=32)] = None,
    key: Annotated[str | None, Form(max_length=128)] = None,
):
    method = METHODS.get(method_id)
    if method is None:
        raise HTTPException(404, "Watermark method not found.")
    if action not in {method.action, "detect"}:
        raise HTTPException(422, "This method does not support the selected action.")
    if method.keyed and not key:
        raise HTTPException(422, "Enter a key.")
    if action == "generate" or method.media == "text":
        if not text.strip():
            raise HTTPException(422, "Enter text.")
        media = text
    elif method.media == "image":
        media = read_image(file)
    else:
        media = read_audio(file)

    mark = None
    if method.payload == "logo" and action == "embed":
        mark = read_image(logo)
    elif method.payload == "stamp":
        mark = payload or "Stega!!"
        if len(mark.encode("utf-8")) > 7:
            raise HTTPException(422, "The StegaStamp message must be at most 7 UTF-8 bytes.")
    elif method.payload == "audio_id":
        value = payload or "16723"
        if not value.isascii() or not value.isdecimal() or int(value) > 65535:
            raise HTTPException(422, "Enter a whole number between 0 and 65535.")
        mark = int(value)

    with inference_lock:
        try:
            if method.keyed:
                from api.transformers.gradcam_jnd_watermark import GradCAMJNDWatermarkTransformer

                transformer = GradCAMJNDWatermarkTransformer(key=key, gradcam=gradcam_model())
            else:
                transformer = load_transformer(method_id)
        except Exception as exc:
            logger.exception("Could not load %s", method_id)
            raise HTTPException(503, "The model is unavailable. Check your connection and the server log.") from exc

        try:
            if action == "detect":
                return detect(transformer, method, media, mark)
            if action == "generate":
                result, _ = transformer.generate(media)
                if method.media == "text":
                    return {"text": result}
            else:
                result = transformer.embed(media, mark)
                if method.media == "audio":
                    from scipy.io import wavfile

                    samples, rate = result
                    output = BytesIO()
                    wavfile.write(output, rate, (samples.clip(-1, 1) * 32767).astype("int16"))
                    return download(output.getvalue(), "audio/wav", f"{method_id}.wav")
                if isinstance(result, tuple):
                    result, _ = result
            return download(png(result), "image/png", f"{method_id}.png")
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            logger.exception("Could not run %s for %s", action, method_id)
            raise HTTPException(500, "Processing failed. Check the server log for details.") from exc


dist = Path(__file__).resolve().parents[1] / "web" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="web")
