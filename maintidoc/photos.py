"""Photos envoyées par les utilisateurs (API, interface, bot)."""
from __future__ import annotations

import io
import os
import tempfile
import uuid
from pathlib import Path

from PIL import Image, ImageOps

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 40_000_000
# dossier lu aussi par le serveur MCP
PHOTO_DIR = Path(os.getenv("PHOTO_DIR", tempfile.gettempdir()))


class PhotoTooLarge(ValueError):
    pass


def save_photo(data: bytes) -> Path:
    """Réencode la photo : seule une vraie image, sans métadonnées ni nom fourni par l'utilisateur, touche le disque.
    L'appelant supprime le fichier après usage."""
    if len(data) > MAX_BYTES:
        raise PhotoTooLarge("Photo trop lourde (8 Mo maximum).")
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as img:
            if img.width * img.height > MAX_PIXELS:  # lu dans l'en-tête, avant de décompresser
                raise PhotoTooLarge("Photo trop grande (40 mégapixels maximum).")
            img = ImageOps.exif_transpose(img).convert("RGB")  # orientation du téléphone
            img.thumbnail((2000, 2000))
            path = PHOTO_DIR / f"maintidoc_{uuid.uuid4().hex}.jpg"
            img.save(path, "JPEG", quality=90)
            return path
    except PhotoTooLarge:
        raise
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise ValueError("Photo illisible : JPEG ou PNG attendu.") from None
