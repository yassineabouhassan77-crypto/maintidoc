"""Pipeline d'ingestion multimodale.

PDF ──► LlamaIndex (PyMuPDFReader) ──► texte par page ──► SentenceSplitter ──► BGE-M3 ──► PGVector
    ──► PyMuPDF   ──► tableaux (Markdown) ───────────────────────────────────► BGE-M3 ──► PGVector
    ──► PyMuPDF   ──► images ──► CLIP (vecteur image) ─────────────────────────────────► PGVector (images)
                              └► VLM Qwen2.5-VL (description) ──► BGE-M3 ──────────────► PGVector (texte)
"""
from __future__ import annotations

import hashlib
import re
import logging
from pathlib import Path
from typing import Callable

import pymupdf as fitz  # PyMuPDF
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.readers.file import PyMuPDFReader

from . import models
from .config import settings
from .store import image_store, text_store

log = logging.getLogger(__name__)
Progress = Callable[[str, float], None]


def _noop(msg: str, frac: float) -> None:
    log.info("[%3d%%] %s", int(frac * 100), msg)


# ---------------------------------------------------------------- extraction
def extract_text_documents(pdf: Path) -> list[Document]:
    """Texte page par page via le lecteur LlamaIndex (métadonnées : source, page)."""
    docs = PyMuPDFReader().load_data(file_path=str(pdf))
    out = []
    for d in docs:
        page = int(d.metadata.get("source", 0)) if str(d.metadata.get("source", "")).isdigit() else None
        out.append(Document(text=d.text, metadata={
            "source": pdf.name, "page": page, "type": "text"}))
    return out


_CAPTION_RE = re.compile(r"^\s*(Table|Tableau)\s+\d+\s*[:.].*", re.IGNORECASE | re.MULTILINE)


def extract_tables(pdf: Path) -> list[Document]:
    """Tableaux détectés par PyMuPDF (find_tables), convertis en Markdown + légende « Table N: »."""
    out = []
    doc = fitz.open(str(pdf))
    for pno, page in enumerate(doc, start=1):
        captions = [m.group(0).strip() for m in _CAPTION_RE.finditer(page.get_text())]
        tabs = page.find_tables(strategy="lines").tables or page.find_tables(strategy="text").tables
        for tno, t in enumerate(tabs, start=1):
            if t.row_count < 2 or t.col_count < 2:
                continue
            md = t.to_markdown().replace("<br>", " / ").replace("_", "")
            cap = captions[tno - 1] if captions and tno <= len(captions) else f"Tableau {tno}"
            out.append(Document(
                text=f"{cap} (page {pno})\n{md}",
                metadata={"source": pdf.name, "page": pno, "type": "table", "table_index": tno},
            ))
    doc.close()
    return out


def extract_images(pdf: Path) -> list[dict]:
    """Images bitmap embarquées + rendu des figures vectorielles (zones de dessin) par page."""
    doc = fitz.open(str(pdf))
    out_dir = settings.image_dir / pdf.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    images, seen = [], set()

    for pno, page in enumerate(doc, start=1):
        page_text = page.get_text()
        # 1) images bitmap
        for img in page.get_images(full=True):
            xref = img[0]
            pix = fitz.Pixmap(doc, xref)
            if pix.width < settings.min_image_px or pix.height < settings.min_image_px:
                continue
            if pix.n - pix.alpha >= 4:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            digest = hashlib.md5(pix.samples).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            path = out_dir / f"p{pno}_img{xref}.png"
            pix.save(str(path))
            images.append({"path": str(path), "page": pno, "context": page_text})

        # 2) figures vectorielles (ex. architecture du Transformer) : on regroupe les dessins
        drawings = [d["rect"] for d in page.get_drawings() if d["rect"].width > 5 or d["rect"].height > 5]
        if len(drawings) > 30:
            r = drawings[0]
            for d in drawings[1:]:
                r |= d
            if r.width > 120 and r.height > 120 and r.height < page.rect.height * 0.95:
                pix = page.get_pixmap(clip=r + (-10, -10, 10, 10), dpi=150)
                path = out_dir / f"p{pno}_figure.png"
                pix.save(str(path))
                images.append({"path": str(path), "page": pno, "context": page_text})
    doc.close()
    return images


# ---------------------------------------------------------------- indexation
def ingest_pdf(pdf_path: str | Path, caption: bool = True, progress: Progress = _noop) -> dict:
    pdf = Path(pdf_path)
    embed = models.text_embedder()

    progress("Extraction du texte (LlamaIndex)…", 0.05)
    text_docs = extract_text_documents(pdf)

    progress("Extraction des tableaux…", 0.15)
    table_docs = extract_tables(pdf)

    progress("Extraction des images…", 0.25)
    imgs = extract_images(pdf)

    # Images : vecteur CLIP + description VLM
    image_nodes, caption_docs = [], []
    for i, im in enumerate(imgs):
        progress(f"Image {i + 1}/{len(imgs)} : CLIP + description…", 0.3 + 0.4 * i / max(len(imgs), 1))
        desc = models.caption_image(im["path"], im["context"]) if caption else \
            f"Image page {im['page']}. Contexte : {im['context'][:500]}"
        meta = {"source": pdf.name, "page": im["page"], "type": "image", "image_path": im["path"]}
        image_nodes.append(TextNode(text=desc, metadata=meta, embedding=models.clip_embed_image(im["path"])))
        caption_docs.append(Document(text=f"[Description d'image, page {im['page']}] {desc}", metadata=meta))

    progress("Découpage + embeddings + écriture PGVector (texte)…", 0.75)
    splitter = SentenceSplitter(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    # tableaux et légendes : on ne les découpe pas (un nœud = un objet)
    nodes = splitter.get_nodes_from_documents(text_docs)
    nodes += [TextNode(text=d.text, metadata=d.metadata) for d in table_docs + caption_docs]
    for n in nodes:  # métadonnées non incluses dans le vecteur, mais conservées
        n.excluded_embed_metadata_keys = ["image_path", "table_index"]

    ctx = StorageContext.from_defaults(vector_store=text_store())
    VectorStoreIndex(nodes, storage_context=ctx, embed_model=embed, show_progress=True)

    progress("Écriture PGVector (images CLIP)…", 0.92)
    if image_nodes:
        image_store().add(image_nodes)

    progress("Indexation terminée.", 1.0)
    return {"pdf": pdf.name, "pages": len(text_docs), "text_chunks": len(nodes) - len(table_docs) - len(caption_docs),
            "tables": len(table_docs), "images": len(image_nodes)}
