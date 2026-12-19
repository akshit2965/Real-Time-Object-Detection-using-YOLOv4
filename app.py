"""Browser frames and uploads are processed without retaining uploaded images."""
import io
import math
import os
import warnings

from flask import Flask, jsonify, render_template, request
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import HTTPException

from detector import Detector

Image.MAX_IMAGE_PIXELS = 16_000_000
MAX_IMAGE_BYTES = 4_000_000


def create_app(detector=None, camera_detector=None):
    app = Flask(__name__)
    # Leave room for multipart metadata below Vercel's 4.5 MB request limit.
    app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES + 100_000
    # Multipart decoding needs room for a 64 KiB chunk plus boundary metadata.
    app.config["MAX_FORM_MEMORY_SIZE"] = 128 * 1024
    app.config["MAX_FORM_PARTS"] = 10
    # Initialize the model on first detection so cold starts can serve the UI.
    model = detector if detector is not None else Detector()
    camera_model = camera_detector if camera_detector is not None else Detector(tiny=True)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/healthz")
    def health():
        return jsonify(status="ok", model="YOLOv4", model_loaded=getattr(model, "ready", False),
                       camera_model="YOLOv4-tiny", camera_model_loaded=getattr(camera_model, "ready", False))

    @app.post("/api/detect")
    def detect():
        mode = request.form.get("mode", "image")
        if mode not in {"image", "camera"}:
            return jsonify(error="Mode must be image or camera."), 400
        upload = request.files.get("image")
        if upload is None:
            return jsonify(error="Choose an image or start your camera."), 400
        image_bytes = upload.read(MAX_IMAGE_BYTES + 1)
        if len(image_bytes) > MAX_IMAGE_BYTES:
            return jsonify(error="Image upload must be 4 MB or smaller."), 413
        try:
            threshold = float(request.form.get("confidence", "0.5"))
            if not math.isfinite(threshold) or not 0.1 <= threshold <= 0.95:
                raise ValueError
        except ValueError:
            return jsonify(error="Confidence must be between 0.1 and 0.95."), 400
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(image_bytes)) as source:
                    if source.format not in {"JPEG", "PNG", "WEBP"}:
                        return jsonify(error="Use a JPEG, PNG, or WebP image."), 415
                    if source.width * source.height > Image.MAX_IMAGE_PIXELS:
                        return jsonify(error="Image must be 16 megapixels or smaller."), 413
                    picture = ImageOps.exif_transpose(source).convert("RGB")
                    picture.thumbnail((640, 640) if mode == "camera" else (1280, 1280))
                    frame = cv2.cvtColor(np.asarray(picture), cv2.COLOR_RGB2BGR)
        except (UnidentifiedImageError, OSError, ValueError):
            return jsonify(error="This image could not be decoded. Try another image."), 400
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            return jsonify(error="Image must be 16 megapixels or smaller."), 413
        selected_model = camera_model if mode == "camera" else model
        result = selected_model.detect(frame, threshold)
        if result is None:
            response = jsonify(error="The detector is busy. Please try again shortly.")
            response.headers["Retry-After"] = "1"
            return response, 503
        return jsonify(result)

    @app.errorhandler(HTTPException)
    def http_error(error):
        message = "Image upload must be 4 MB or smaller." if error.code == 413 else error.description
        return jsonify(error=message), error.code

    @app.errorhandler(Exception)
    def server_error(error):
        app.logger.exception("Detection request failed")
        return jsonify(error="Detection failed. Please try again."), 500

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Permissions-Policy"] = "camera=(self), microphone=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; "
            "style-src 'self'; script-src 'self'; connect-src 'self'; "
            "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
