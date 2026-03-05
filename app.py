from flask import Flask, render_template, request, send_file, jsonify
from rembg import remove, new_session
from PIL import Image
import io
import os
import time
import logging

# ── App setup ──────────────────────────────────────────────────────────────────
app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB upload limit

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Pre-load rembg model at startup (avoids first-request delay) ───────────────
logger.info("Loading rembg model (u2net)…")
SESSION = new_session("u2net")
logger.info("Model loaded — ready to process images.")

# ── Supported output formats ───────────────────────────────────────────────────
ALLOWED_FORMATS = {
    "png":  ("PNG",  "image/png"),
    "jpg":  ("JPEG", "image/jpeg"),
    "jpeg": ("JPEG", "image/jpeg"),
    "webp": ("WEBP", "image/webp"),
    "bmp":  ("BMP",  "image/bmp"),
    "tiff": ("TIFF", "image/tiff"),
    "tif":  ("TIFF", "image/tiff"),
    "gif":  ("GIF",  "image/gif"),
    "ico":  ("ICO",  "image/x-icon"),
}

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/remove", methods=["POST"])
def remove_bg():
    # ── Validate input ──────────────────────────────────────────────────────────
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    raw_format = request.form.get("format", "png").lower().strip(".")
    if raw_format not in ALLOWED_FORMATS:
        return jsonify({"error": f"Unsupported format '{raw_format}'. Allowed: {', '.join(ALLOWED_FORMATS)}."}), 400

    pil_format, mime_type = ALLOWED_FORMATS[raw_format]

    try:
        t0 = time.perf_counter()

        # ── Read image bytes directly (no disk I/O) ─────────────────────────────
        img_bytes = file.read()
        input_image = Image.open(io.BytesIO(img_bytes)).convert("RGBA")

        # ── Remove background using pre-loaded session ──────────────────────────
        output_image: Image.Image = remove(input_image, session=SESSION)

        # ── Convert to requested format ─────────────────────────────────────────
        output_image = _convert_for_format(output_image, pil_format)

        # ── Encode to bytes ─────────────────────────────────────────────────────
        output_buffer = io.BytesIO()
        save_kwargs = _get_save_kwargs(pil_format)
        output_image.save(output_buffer, format=pil_format, **save_kwargs)
        output_buffer.seek(0)

        elapsed = time.perf_counter() - t0
        logger.info("Processed '%s' → %s in %.2fs", file.filename, pil_format, elapsed)

        return send_file(
            output_buffer,
            mimetype=mime_type,
            as_attachment=False,
            download_name=f"moonbg_removed.{raw_format}",
        )

    except Exception as exc:
        logger.exception("Error processing image: %s", exc)
        return jsonify({"error": f"Processing failed: {str(exc)}"}), 500


# ── Helpers ────────────────────────────────────────────────────────────────────
def _convert_for_format(image: Image.Image, pil_format: str) -> Image.Image:
    """
    Formats that don't support alpha require flattening onto a white background.
    PNG, WEBP, TIFF keep transparency. JPEG, BMP, GIF, ICO do not.
    """
    no_alpha_formats = {"JPEG", "BMP", "GIF", "ICO"}

    if pil_format in no_alpha_formats:
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        background.paste(image, mask=image.split()[3])  # use alpha channel as mask
        return background.convert("RGB")

    # ICO requires specific size handling
    if pil_format == "ICO":
        image = image.convert("RGBA")
        image.thumbnail((256, 256), Image.LANCZOS)
        return image

    return image  # keep RGBA for PNG / WEBP / TIFF


def _get_save_kwargs(pil_format: str) -> dict:
    """Return optimal save arguments per format."""
    if pil_format == "JPEG":
        return {"quality": 95, "optimize": True}
    if pil_format == "PNG":
        return {"optimize": True}
    if pil_format == "WEBP":
        return {"quality": 95, "method": 6}
    return {}


# ── Run ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Use threaded=True so multiple uploads can be handled concurrently
    app.run(debug=False, threaded=True, host="0.0.0.0", port=5000)