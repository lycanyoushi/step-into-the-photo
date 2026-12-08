"""Send the photograph, the visitor and a prompt to a generative image editor.

Four multi-image editors are supported:
    kontext   fal.ai  fal-ai/flux-pro/kontext/max/multi   (FLUX.1 Kontext [max])   needs FAL_KEY
    qwen      fal.ai  fal-ai/qwen-image-edit-plus          (Qwen-Image-Edit-2509)   needs FAL_KEY
    openai    OpenAI  gpt-image-2 or OPENAI_IMAGE_MODEL    (images/edits)           needs OPENAI_API_KEY
    gemini    Google  Gemini API, Nano Banana image model                          needs GEMINI_API_KEY

The OpenAI editor ignores the seed and takes quality from OPENAI_IMAGE_QUALITY (low,
medium or high; high unset). The Gemini model defaults to gemini-3.1-flash-image
("Nano Banana 2", stable); set GEMINI_IMAGE_MODEL to try another, such as
gemini-nano-banana-2.1 or gemini-3-pro-image.

Keys are read from the environment when a request is made; they are never logged or
returned. Images are sent to the chosen service, so the photos leave this machine.
Results are cached under the model cache directory, keyed by a hash of the inputs, so
re-running an evaluation does not pay twice.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time

import numpy as np
import requests
from PIL import Image

from server.weights import CACHE

ENDPOINTS = {
    "kontext": "fal-ai/flux-pro/kontext/max/multi",
    "qwen": "fal-ai/qwen-image-edit-plus",
    "openai": "gpt-image",
}
QUEUE = "https://queue.fal.run/"
OPENAI_URL = "https://api.openai.com/v1/images/edits"
# The sizes the gpt-image editors can return, by aspect ratio.
OPENAI_SIZES = {"1024x1024": 1.0, "1536x1024": 1.5, "1024x1536": 2 / 3}
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
GEMINI_MODEL = "gemini-3.1-flash-image"
GEMINI_RATIOS = {"21:9": 21 / 9, "16:9": 16 / 9, "3:2": 3 / 2, "4:3": 4 / 3, "5:4": 5 / 4, "1:1": 1.0,
                 "4:5": 4 / 5, "3:4": 3 / 4, "2:3": 2 / 3, "9:16": 9 / 16}
GENERATIONS = CACHE / "generations"
KONTEXT_RATIOS = {"21:9": 21 / 9, "16:9": 16 / 9, "4:3": 4 / 3, "3:2": 3 / 2, "1:1": 1.0,
                  "2:3": 2 / 3, "3:4": 3 / 4, "9:16": 9 / 16, "9:21": 9 / 21}


def build_prompt(placement: str) -> str:
    where = placement.strip().rstrip(".") or "where a person would naturally stand"
    return (
        "The first image is a photograph. The second image shows the person, or the people, to add. "
        f"Add everyone from the second image into the photograph, {where}. "
        "Keep the camera framing of the photograph identical: do not zoom, crop or widen the view. "
        "Do not move, resize or re-pose anyone already in the photograph; fit the new people around "
        "them at a matching scale, cropped by the frame if need be. "
        "Match the photograph's lighting direction, colour, focus and grain, with a natural shadow. "
        "Do not change anything else in the photograph: keep every person already in it, "
        "their poses, clothing, and the background exactly as they are."
    )


def available() -> bool:
    return bool(os.environ.get("FAL_KEY") or os.environ.get("OPENAI_API_KEY"))


def gemini_available() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def _image_bytes(rgb: np.ndarray, side: int = 1536) -> bytes:
    im = Image.fromarray(rgb)
    im.thumbnail((side, side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=93)
    return buf.getvalue()


def _data_uri(rgb: np.ndarray, side: int = 1536) -> str:
    im = Image.fromarray(rgb)
    im.thumbnail((side, side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=93)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _png_bytes(rgb: np.ndarray, side: int = 1536) -> bytes:
    im = Image.fromarray(rgb)
    im.thumbnail((side, side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _generate_openai(scene: np.ndarray, visitor: np.ndarray | None, prompt: str, timeout: float):
    h, w = scene.shape[:2]
    model = os.environ.get("OPENAI_IMAGE_MODEL", "gpt-image-2")
    size = min(OPENAI_SIZES, key=lambda k: abs(np.log(OPENAI_SIZES[k] / (w / h))))
    quality = os.environ.get("OPENAI_IMAGE_QUALITY", "high")
    parts = [_png_bytes(scene)] + ([] if visitor is None else [_png_bytes(visitor)])
    digest = hashlib.sha256(
        json.dumps({"endpoint": model, "prompt": prompt, "size": size, "quality": quality},
                   sort_keys=True).encode() + b"".join(parts)).hexdigest()[:24]
    cached = GENERATIONS / f"openai-{digest}.png"
    info = {"endpoint": model, "prompt": prompt, "size": size, "quality": quality, "cache": str(cached)}
    if cached.is_file():
        return np.array(Image.open(cached).convert("RGB")), {**info, "cached": True}

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Set the OPENAI_API_KEY environment variable (your OpenAI key) before starting the studio.")
    start = time.time()

    def call(extra):
        return requests.post(
            OPENAI_URL,
            headers={"Authorization": f"Bearer {key}"},
            data={"model": model, "prompt": prompt, "size": size, "n": 1,
                  "quality": quality, **extra},
            files=[("image[]", (f"image{i}.png", p, "image/png"))
                   for i, p in enumerate(parts)],
            timeout=timeout)

    # input_fidelity keeps faces closer to the inputs, but not every model takes it.
    r = call({"input_fidelity": "high"})
    if r.status_code == 400 and "input_fidelity" in r.text:
        r = call({})
    if r.status_code >= 400:
        raise RuntimeError(f"OpenAI refused the request ({r.status_code}): {_reason(r)}")
    raw = base64.b64decode(r.json()["data"][0]["b64_json"])
    rgb = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    GENERATIONS.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(cached)
    return rgb, {**info, "cached": False, "seconds": round(time.time() - start, 1)}


def _payload(model: str, scene: np.ndarray, visitor: np.ndarray | None, prompt: str, seed: int) -> dict:
    h, w = scene.shape[:2]
    urls = [_data_uri(scene)] + ([] if visitor is None else [_data_uri(visitor)])
    body = {"prompt": prompt, "image_urls": urls,
            "num_images": 1, "output_format": "png", "seed": seed}
    if model == "kontext":
        body["aspect_ratio"] = min(KONTEXT_RATIOS, key=lambda k: abs(np.log(KONTEXT_RATIOS[k] / (w / h))))
        body["guidance_scale"] = 3.5
    else:
        k = min(1.0, 1536 / max(w, h))
        body["image_size"] = {"width": int(round(w * k / 16) * 16), "height": int(round(h * k / 16) * 16)}
        body["num_inference_steps"] = 50
        body["guidance_scale"] = 4
    return body


def generate(scene: np.ndarray, visitor: np.ndarray | None, placement: str, model: str = "kontext",
             seed: int = 7, timeout: float = 240.0, prompt: str | None = None):
    """Return (generated RGB array, info). Raises RuntimeError with a readable message.

    With visitor=None only the scene is sent — a whole-scene edit (a relight, a
    background swap); pass the full instruction as `prompt`."""
    if model == "gemini":
        return _generate_gemini(scene, visitor, prompt or build_prompt(placement), timeout)
    if model not in ENDPOINTS:
        raise ValueError(f"Unknown model {model!r}; use one of {', '.join(ENDPOINTS)}.")
    prompt = prompt or build_prompt(placement)
    if model == "openai":
        return _generate_openai(scene, visitor, prompt, timeout)
    body = _payload(model, scene, visitor, prompt, seed)
    digest = hashlib.sha256(json.dumps({"endpoint": ENDPOINTS[model], **body}, sort_keys=True).encode()).hexdigest()[:24]
    cached = GENERATIONS / f"{model}-{digest}.png"
    info = {"endpoint": ENDPOINTS[model], "prompt": prompt, "seed": seed, "cache": str(cached)}
    if cached.is_file():
        return np.array(Image.open(cached).convert("RGB")), {**info, "cached": True}

    key = os.environ.get("FAL_KEY")
    if not key:
        raise RuntimeError("Set the FAL_KEY environment variable (your fal.ai API key) before starting the studio.")
    headers = {"Authorization": f"Key {key}", "Content-Type": "application/json"}
    start = time.time()
    r = requests.post(QUEUE + ENDPOINTS[model], headers=headers, json=body, timeout=60)
    if r.status_code >= 400:
        raise RuntimeError(f"fal.ai refused the request ({r.status_code}): {_reason(r)}")
    job = r.json()
    status_url, response_url = job["status_url"], job["response_url"]
    while True:
        if time.time() - start > timeout:
            requests.put(job.get("cancel_url", status_url.replace("/status", "/cancel")), headers=headers, timeout=20)
            raise RuntimeError(f"fal.ai did not finish within {timeout:.0f} s.")
        time.sleep(1.5)
        s = requests.get(status_url, headers=headers, timeout=30)
        if s.status_code >= 400:
            raise RuntimeError(f"fal.ai status failed ({s.status_code}): {_reason(s)}")
        state = s.json()
        if state.get("status") == "COMPLETED":
            if state.get("error"):
                raise RuntimeError(f"fal.ai generation failed: {state['error']}")
            break
    res = requests.get(response_url, headers=headers, timeout=60)
    if res.status_code >= 400:
        raise RuntimeError(f"fal.ai result failed ({res.status_code}): {_reason(res)}")
    out = res.json()
    if any(out.get("has_nsfw_concepts") or []):
        raise RuntimeError("fal.ai's safety filter blocked the result.")
    url = out["images"][0]["url"]
    if url.startswith("data:"):
        raw = base64.b64decode(url.split(",", 1)[1])
    else:
        img = requests.get(url, timeout=120)
        img.raise_for_status()
        raw = img.content
    rgb = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    GENERATIONS.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(cached)
    return rgb, {**info, "cached": False, "seconds": round(time.time() - start, 1), "seed": out.get("seed", seed)}


def _generate_gemini(scene: np.ndarray, visitor: np.ndarray, prompt: str, timeout: float):
    """Gemini API image editing (the "Interactions" endpoint): text, photograph, visitor -> one image."""
    model = os.environ.get("GEMINI_IMAGE_MODEL", GEMINI_MODEL)
    h, w = scene.shape[:2]
    ratio = min(GEMINI_RATIOS, key=lambda k: abs(np.log(GEMINI_RATIOS[k] / (w / h))))
    body = {
        "model": model,
        "input": [
            {"type": "text", "text": prompt},
            {"type": "image", "mime_type": "image/jpeg",
             "data": base64.b64encode(_image_bytes(scene, 2048)).decode("ascii")},
        ] + ([] if visitor is None else [
            {"type": "image", "mime_type": "image/jpeg",
             "data": base64.b64encode(_image_bytes(visitor, 1536)).decode("ascii")}]),
        # 2K output: a 1K result is visibly soft once scaled to a phone photo.
        "response_format": {"type": "image", "aspect_ratio": ratio, "image_size": "2K"},
    }
    digest = hashlib.sha256(json.dumps({"endpoint": GEMINI_URL, **body}, sort_keys=True).encode()).hexdigest()[:24]
    cached = GENERATIONS / f"gemini-{digest}.png"
    info = {"endpoint": f"Gemini API {model}", "prompt": prompt, "cache": str(cached)}
    if cached.is_file():
        return np.array(Image.open(cached).convert("RGB")), {**info, "cached": True}

    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Set the GEMINI_API_KEY environment variable (your Gemini API key) before starting the studio.")
    start = time.time()
    r = requests.post(GEMINI_URL, headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                      json=body, timeout=timeout)
    if r.status_code == 402:
        raise RuntimeError("The Gemini API needs credit: add prepaid credit on the AI Studio billing page.")
    if r.status_code >= 400:
        raise RuntimeError(f"The Gemini API refused the request ({r.status_code}): {_reason(r)}")
    out = r.json()
    raw = _gemini_image(out)
    if raw is None:
        raise RuntimeError("The Gemini API returned no image" + _gemini_why(out))
    rgb = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    GENERATIONS.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(cached)
    return rgb, {**info, "cached": False, "seconds": round(time.time() - start, 1)}


def _gemini_image(out: dict) -> bytes | None:
    """The last image in a Gemini response, in either documented layout."""
    found = None
    img = out.get("output_image") or out.get("outputImage")
    if isinstance(img, dict) and img.get("data"):
        found = img["data"]
    for step in out.get("steps") or []:  # Interactions API
        if step.get("type") in ("model_output", None):
            for block in step.get("content") or []:
                if block.get("type") == "image" and block.get("data"):
                    found = block["data"]
    for cand in out.get("candidates") or []:  # older generateContent layout
        for part in (cand.get("content") or {}).get("parts") or []:
            inline = part.get("inlineData") or part.get("inline_data") or {}
            if inline.get("data"):
                found = inline["data"]
    return base64.b64decode(found) if found else None


def _gemini_why(out: dict) -> str:
    """Whatever the response says instead of an image: a block reason or the model's text."""
    reasons = []
    feedback = out.get("promptFeedback") or out.get("prompt_feedback") or {}
    if feedback.get("blockReason") or feedback.get("block_reason"):
        reasons.append(f"the prompt was blocked ({feedback.get('blockReason') or feedback.get('block_reason')})")
    for cand in out.get("candidates") or []:
        if cand.get("finishReason") not in (None, "STOP"):
            reasons.append(f"it stopped with {cand['finishReason']}")
    texts = [b.get("text", "") for step in out.get("steps") or [] for b in step.get("content") or []
             if b.get("type") == "text"]
    texts += [p.get("text", "") for c in out.get("candidates") or [] for p in (c.get("content") or {}).get("parts") or []]
    said = " ".join(t for t in texts if t).strip()
    if said:
        reasons.append(f'it said: "{said[:300]}"')
    return (": " + "; ".join(reasons) + ".") if reasons else ". Try again, or try another prompt."


def _reason(response) -> str:
    try:
        j = response.json()
        detail = j.get("detail") or j.get("error") or j
        return json.dumps(detail)[:400] if not isinstance(detail, str) else detail[:400]
    except ValueError:
        return response.text[:400]
