"""
Asynchronous Image Upscaling Proxy – Mitmproxy Addon
=====================================================

Usage:
    mitmdump -s upscale_proxy.py [--set upscale_model=4] [--set upscale_cache_dir=cache]

Flow:
    1. Client requests an image URL.
    2. Proxy forwards to origin, receives the original image.
    3. On response:
       - Cache HIT  → swap body with upscaled image from cache.
       - Cache MISS → return original immediately, queue background upscale.
    4. Background worker upscales the image and saves to cache.
    5. Next request for the same URL → cache HIT.
"""

from __future__ import annotations

import hashlib
import io
import logging
import threading
from pathlib import Path

from mitmproxy import ctx, http

logger = logging.getLogger(__name__)

# Image content types we intercept
IMAGE_CONTENT_TYPES = frozenset({
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/tiff",
})

# Minimum image size (bytes) to bother upscaling – skip tiny icons/trackers
MIN_IMAGE_SIZE = 4096


def _url_hash(url: str) -> str:
    """Deterministic short hash of a URL for cache filenames."""
    return hashlib.md5(url.encode()).hexdigest()


def _is_image_response(flow: http.HTTPFlow) -> bool:
    """Check if the response carries an image we should process."""
    resp = flow.response
    if resp is None or resp.content is None:
        return False

    content_type = resp.headers.get("content-type", "")
    # Strip parameters like "; charset=..."
    mime = content_type.split(";")[0].strip().lower()

    if mime not in IMAGE_CONTENT_TYPES:
        return False

    if len(resp.content) < MIN_IMAGE_SIZE:
        return False

    return True


def _upscale_image(
    image_bytes: bytes,
    output_path: Path,
    model: int,
    gpuid: int,
) -> None:
    """Run Real-ESRGAN upscaling in a background thread. Saves result to output_path."""
    # Import lazily – heavy libraries, only needed in the worker thread
    from PIL import Image
    from realesrgan_ncnn_py import Realesrgan

    try:
        img = Image.open(io.BytesIO(image_bytes))
        engine = Realesrgan(gpuid=gpuid, model=model, tilesize=0)
        upscaled = engine.process_pil(img)

        # Write to a temp file first, then rename – atomic on same filesystem
        tmp_path = output_path.with_suffix(".tmp.png")
        upscaled.save(tmp_path, format="PNG")
        tmp_path.rename(output_path)

        logger.info("Upscaled → %s  (%dx%d → %dx%d)", output_path.name,
                     img.size[0], img.size[1], upscaled.size[0], upscaled.size[1])
    except Exception:
        logger.exception("Upscale failed for %s", output_path.name)
        # Clean up partial file
        tmp_path = output_path.with_suffix(".tmp.png")
        tmp_path.unlink(missing_ok=True)


class ImageUpscaleAddon:
    """Mitmproxy addon: async image upscaling with file-based cache."""

    def __init__(self) -> None:
        self._pending: set[str] = set()   # URL hashes currently being upscaled
        self._lock = threading.Lock()

    def load(self, loader):
        loader.add_option(
            name="upscale_cache_dir",
            typespec=str,
            default="cache",
            help="Directory to store upscaled image cache.",
        )
        loader.add_option(
            name="upscale_model",
            typespec=int,
            default=4,
            help="Real-ESRGAN model index (0-4). 4 = realesrgan-x4plus for photos.",
        )
        loader.add_option(
            name="upscale_gpuid",
            typespec=int,
            default=0,
            help="GPU ID for Vulkan (-1 = CPU, 0 = first GPU).",
        )

    def response(self, flow: http.HTTPFlow) -> None:
        if not _is_image_response(flow):
            return

        url = flow.request.pretty_url
        h = _url_hash(url)
        cache_dir = Path(ctx.options.upscale_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_file = cache_dir / f"{h}.png"

        # ── Cache HIT ──
        if cached_file.is_file():
            logger.info("Cache HIT  [%s] %s", h[:8], url)
            upscaled_bytes = cached_file.read_bytes()
            flow.response.content = upscaled_bytes
            flow.response.headers["content-type"] = "image/png"
            flow.response.headers["content-length"] = str(len(upscaled_bytes))
            flow.response.headers["x-upscale-proxy"] = "hit"
            return

        # ── Cache MISS ──
        logger.info("Cache MISS [%s] %s", h[:8], url)
        flow.response.headers["x-upscale-proxy"] = "miss"

        # Queue background upscale (skip if already in progress)
        with self._lock:
            if h in self._pending:
                logger.debug("Already queued [%s], skipping", h[:8])
                return
            self._pending.add(h)

        original_bytes = flow.response.content
        model = ctx.options.upscale_model
        gpuid = ctx.options.upscale_gpuid

        def _worker():
            try:
                _upscale_image(original_bytes, cached_file, model, gpuid)
            finally:
                with self._lock:
                    self._pending.discard(h)

        thread = threading.Thread(target=_worker, daemon=True, name=f"upscale-{h[:8]}")
        thread.start()


addons = [ImageUpscaleAddon()]
