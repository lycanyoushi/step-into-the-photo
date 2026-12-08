"""Local photo studio. Run python app.py and visit http://127.0.0.1:5181."""

import argparse
import base64
import io
import json
import math
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_file
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from server.imaging import PhotoTools
from server.depth import SceneDepth
from server.harmonize import Harmonizer
from server.placement_targets import PlacementTargets
from generative.api import blueprint as pose_generation
from server import fal as generative_api
from server import protect as protection


ROOT = Path(__file__).resolve().parent

try:
    from pillow_heif import register_heif_opener
except ImportError:
    register_heif_opener = None
else:
    register_heif_opener()


def read_image(field, is_mask=False, max_pixels=16_000_000):
    file = request.files.get(field)
    if file is None:
        raise ValueError(f"Upload the {field} file.")
    try:
        with Image.open(file.stream) as source:
            w, h = source.size
            if min(w, h) < 8 or w * h > max_pixels:
                raise ValueError(f"Use an image at least 8 pixels on each side and at most {max_pixels // 1_000_000} megapixels.")
            oriented = ImageOps.exif_transpose(source)
            if is_mask and "A" in oriented.getbands():
                alpha = oriented.getchannel("A")
                if alpha.getextrema()[0] < 255:
                    return np.array(alpha)
            return np.array(oriented.convert("L" if is_mask else "RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"The {field} file could not be decoded.") from exc


def read_points(width, height):
    try:
        points = json.loads(request.form.get("points", "[]"))
    except json.JSONDecodeError as exc:
        raise ValueError("Points must be a JSON list of x, y, and label values.") from exc
    if not isinstance(points, list) or not 1 <= len(points) <= 128:
        raise ValueError("Supply between 1 and 128 selection points.")
    coords = []
    labels = []
    for point in points:
        if not isinstance(point, dict):
            raise ValueError("Each point needs x, y, and label.")
        x, y, label = point.get("x"), point.get("y"), point.get("label")
        if (type(x) not in (int, float) or type(y) not in (int, float)
                or not 0 <= x < width or not 0 <= y < height
                or not math.isfinite(x) or not math.isfinite(y)):
            raise ValueError("Each point must fall inside the photo.")
        if type(label) is not int or label not in (0, 1):
            raise ValueError("Use label 1 for foreground or 0 for background.")
        coords.append((x, y))
        labels.append(label)
    if 1 not in labels:
        raise ValueError("Add a foreground point inside the person.")
    return np.array(coords, dtype=np.float32), np.array(labels, dtype=np.int32)


def png_response(pixels, header, method):
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    buffer.seek(0)
    response = send_file(buffer, mimetype="image/png", max_age=0)
    response.headers["Cache-Control"] = "no-store"
    response.headers[header] = method
    return response


def create_app(selection="auto", removal="auto"):
    app = Flask(__name__, static_folder=str(ROOT / "public"), static_url_path="")
    app.config["MAX_CONTENT_LENGTH"] = 48 * 1024 * 1024
    app.register_blueprint(pose_generation)
    photo = PhotoTools(selection, removal)
    depth = SceneDepth()
    placement = PlacementTargets()
    harmonizer = Harmonizer()
    app.extensions["pose_generation_memory"] = photo.generation_memory

    @app.get("/")
    def studio():
        return app.send_static_file("index.html")

    @app.get("/api/status")
    def status():
        return jsonify(**photo.status(), depth=depth.available, placement=placement.available,
                       harmonize=harmonizer.available,
                       heif=register_heif_opener is not None,
                       protect=protection.available(), generative_api=generative_api.available(),
                       gemini_api=generative_api.gemini_available())

    @app.post("/api/placement-targets")
    def placement_targets():
        try:
            targets = placement.detect(read_image("image"), request.form.get("query", ""))
        except FileNotFoundError as exc:
            return jsonify(error=str(exc)), 503
        return jsonify(targets=targets, method=placement.method)

    @app.post("/api/harmonize")
    def harmonize():
        image = read_image("image")
        mask = read_image("mask", is_mask=True)
        if mask.shape != image.shape[:2]:
            raise ValueError("The mask and composite must have identical dimensions.")
        try:
            table, affine = harmonizer.table(image, mask)
        except FileNotFoundError as exc:
            return jsonify(error=str(exc)), 503
        return jsonify(grid=int(table.shape[0]), table=base64.b64encode(table.tobytes()).decode("ascii"),
                       affine=affine.tolist(), method=harmonizer.method)

    @app.post("/api/depth")
    def scene_depth():
        try:
            pixels = depth.estimate(read_image("image"))
        except FileNotFoundError as exc:
            return jsonify(error=str(exc)), 503
        return png_response(pixels, "X-Depth-Model", "Depth Anything V2 Small")

    @app.post("/api/decode")
    def decode_photo():
        upload = request.files.get("image")
        if upload is None:
            raise ValueError("Choose a photograph first.")
        try:
            with Image.open(upload.stream) as source:
                if source.width * source.height > 64_000_000:
                    raise ValueError("Choose a photograph of up to 64 megapixels.")
                source.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                oriented = ImageOps.exif_transpose(source)
                if oriented.mode.startswith("I;16"):
                    oriented = Image.fromarray((np.asarray(oriented) / 257).astype(np.uint8))
                has_alpha = "A" in oriented.getbands() or "transparency" in oriented.info
                pixels = np.asarray(oriented.convert("RGBA" if has_alpha else "RGB"))
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise ValueError("This file could not be decoded. Try a JPEG, PNG, WebP, HEIC or TIFF photograph.") from exc
        return png_response(pixels, "X-Decoder", "Pillow")

    @app.post("/api/segment")
    def select_person():
        image = read_image("image")
        h, w = image.shape[:2]
        box = None
        if "box" in request.form:
            raw = json.loads(request.form["box"])
            if (not isinstance(raw, list) or len(raw) != 4
                    or any(type(n) not in (int, float) or not 0 <= n <= 1 for n in raw)
                    or (raw[2] - raw[0]) * w < 2 or (raw[3] - raw[1]) * h < 2):
                raise ValueError("Use a normalized subject box with a positive width and height.")
            box = np.array(raw, dtype=np.float32) * [w - 1, h - 1, w - 1, h - 1]
        points, labels = (read_points(w, h) if box is None or "points" in request.form
                          else (np.empty((0, 2), np.float32), np.empty(0, np.int32)))
        return png_response(photo.segment(image, points, labels, box), "X-Segmenter", photo.status()["segmenter"])

    @app.post("/api/person")
    def find_person():
        """Outline the main person in a photograph of someone, with a soft edge."""
        image = read_image("image")
        try:
            found = placement.detect(image, "person")
        except FileNotFoundError as exc:
            return jsonify(error=str(exc)), 503
        if not found:
            raise ValueError("No person was found in this photograph.")
        # The subject of a portrait is large and confidently a person; passers-by are small.
        area = lambda hit: (hit["box"][2] - hit["box"][0]) * (hit["box"][3] - hit["box"][1])
        subject = max(found, key=lambda hit: area(hit) * hit["score"])
        h, w = image.shape[:2]
        box = np.array(subject["box"], dtype=np.float32) * [w - 1, h - 1, w - 1, h - 1]
        mask = photo.segment(image, np.empty((0, 2), np.float32), np.empty(0, np.int32), box)
        # Draw the outline in by about half a pixel and soften it, so no rim of
        # the old background travels with the person.
        sigma = max(0.8, max(h, w) / 1100)
        soft = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), sigma)
        alpha = np.clip((soft - 0.42) / 0.42, 0, 1)
        return png_response(np.rint(alpha * 255).astype(np.uint8), "X-Segmenter", photo.status()["segmenter"])

    @app.post("/api/remove")
    def remove_person():
        image = read_image("image")
        mask = read_image("mask", is_mask=True)
        if mask.shape != image.shape[:2]:
            raise ValueError("The mask and photo must have identical dimensions.")
        selection = (mask >= 128).astype(np.uint8) * 255
        return png_response(photo.remove(image, selection), "X-Inpainter", photo.status()["remover"])

    @app.post("/api/generate-protected")
    def generate_protected():
        """Ask a generative editor for the composite, then keep the original people.

        Form: scene, visitor (images), optional generated (an image made elsewhere,
        which skips the API), prompt, model (kontext | qwen | openai), band (fraction)."""
        # Full-resolution phone photos (24 MP and more) are the normal input here.
        scene = read_image("scene", max_pixels=40_000_000)
        visitor = read_image("visitor", max_pixels=40_000_000) if "visitor" in request.files else None
        model = request.form.get("model", "kontext")
        if request.form.get("mode") == "scene":
            return generate_scene_protected(scene, model)
        band = float(request.form.get("band", "0.012"))
        if not 0 <= band <= 0.1:
            raise ValueError("Use a band between 0 and 0.1 of the picture's diagonal.")
        info = {"source": "upload"}
        if "generated" in request.files:
            generated = read_image("generated", max_pixels=40_000_000)
        else:
            if visitor is None:
                raise ValueError("Upload the visitor's photo.")
            try:
                generated, info = generative_api.generate(scene, visitor, request.form.get("prompt", ""), model)
            except RuntimeError as exc:
                return jsonify(error=str(exc)), 502
        # keep=faces (default): keep the AI's whole picture and restore every face.
        # keep=people: keep only the visitor from the AI and every original person whole.
        keep = request.form.get("keep", "faces")
        # Every added person gets their own face (the photo may show several); with
        # the switch off the faces are still paired and measured.
        own_face = request.form.get("visitor_face", "1") != "0"
        try:
            if keep == "faces":
                result = protection.protect_faces(scene, generated, visitor, visitor_face=own_face,
                                                  background=request.form.get("background", "1") != "0")
            else:
                result = protection.protect(scene, generated, visitor, band=band)
                if visitor is not None:
                    protection.add_visitor_face(result, visitor, paste=own_face)
        except FileNotFoundError as exc:
            return jsonify(error=str(exc)), 503
        pasted = result.faces.get("pasted")

        def encode(pixels, fmt="JPEG"):
            buffer = io.BytesIO()
            Image.fromarray(pixels).save(buffer, format=fmt, quality=92)
            return f"data:image/{fmt.lower()};base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

        final = pasted if pasted is not None else result.protected
        return jsonify(
            info={k: v for k, v in info.items() if k != "cache"},
            metrics=result.metrics,
            images={
                "original": encode(result.original),
                "generative": encode(result.generated),
                "protected": encode(result.protected, "PNG"),
                "protected_face": encode(pasted, "PNG") if pasted is not None else None,
                "region": encode(protection.overlay(result)),
                "background": (encode(result.faces["background_heat"])
                               if result.faces.get("background_heat") is not None else None),
                "people_faces": encode_checks(protection.face_checks(result, final, visitor), encode),
            },
        )

    def encode_checks(rows, encode):
        """The face check as JSON: each crop becomes a data URL (None stays None)."""
        return [{**r, **{k: (None if r[k] is None else encode(r[k])) for k in ("before", "draft", "result")}}
                for r in rows]

    def face_triptychs(original, aligned, protected_img, masks, graded):
        """Scene edits: per person (the biggest face whose centre is on their
        mask), matching crops of the original, the model's aligned picture and
        the result, plus identity scores for the last two — in the same shape
        `protection.face_checks` returns."""
        faces = protection.detect_faces(original)
        out = []
        for i, m in enumerate(masks):
            f = protection._face_on(m, faces)
            if f is None or f.height < 16:
                continue
            e0 = protection.embed(original, f.kps)
            eg = protection.embed(aligned, f.kps)
            ep = protection.embed(protected_img, f.kps)
            out.append({
                "label": f"Person {i + 1}", "kind": "original", "status": "graded" if graded else "kept",
                "note": None, "face_px": round(f.height),
                "score_draft": None if e0 is None or eg is None else round(float(e0 @ eg), 3),
                "score_result": None if e0 is None or ep is None else round(float(e0 @ ep), 3),
                "before": protection.face_crop(original, f, 256),
                "draft": protection.face_crop(aligned, f, 256),
                "result": protection.face_crop(protected_img, f, 256)})
        return out

    def generate_scene_protected(scene, model):
        """A whole-scene edit (a relight, a background swap): keep it everywhere,
        restore every original person — graded into the new look unless grade=0.

        Form: scene, prompt (the edit), optional generated (skips the API),
        grade (default 1), model."""
        grade = request.form.get("grade", "1") != "0"
        prompt = request.form.get("prompt", "").strip()
        info = {"source": "upload"}
        if "generated" in request.files:
            generated = read_image("generated", max_pixels=40_000_000)
        else:
            if not prompt:
                raise ValueError("Describe the edit, e.g. 'turn the scene into golden hour'.")
            try:
                generated, info = generative_api.generate(scene, None, "", model, prompt=prompt)
            except RuntimeError as exc:
                return jsonify(error=str(exc)), 502
        try:
            out, metrics, masks, aligned = protection.protect_scene(scene, generated, grade=grade)
        except FileNotFoundError as exc:
            return jsonify(error=str(exc)), 503
        union = np.zeros(scene.shape[:2], np.uint8)
        for m in masks:
            union |= m.astype(np.uint8) * 255
        overlay = out.copy()
        contours, _ = cv2.findContours(union, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (80, 220, 120), 3)

        def encode(pixels, fmt="JPEG"):
            buffer = io.BytesIO()
            Image.fromarray(pixels).save(buffer, format=fmt, quality=92)
            return f"data:image/{fmt.lower()};base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

        return jsonify(
            scene_mode=True, info=info, metrics=metrics,
            # The AI draft is sent aligned to the original's frame, so the page can
            # slide it against the result.
            images={"original": encode(scene), "generative": encode(aligned),
                    "protected": encode(out, "PNG"), "region": encode(overlay),
                    "people_faces": encode_checks(face_triptychs(scene, aligned, out, masks, grade), encode)})

    @app.errorhandler(ValueError)
    def invalid(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify(error="The combined upload must fit in 48 MB."), 413

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5181)
    parser.add_argument("--selection", choices=["auto", "grabcut"], default="auto")
    parser.add_argument("--removal", choices=["auto", "telea"], default="auto")
    args = parser.parse_args()
    cv2.setNumThreads(4)
    create_app(args.selection, args.removal).run(host=args.host, port=args.port, threaded=True)
