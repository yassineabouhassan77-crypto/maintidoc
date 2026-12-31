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
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import MetadataMode, TextNode
from llama_index.readers.file import PyMuPDFReader

from . import models
from .config import settings
from .store import delete_source, image_store, text_store

log = logging.getLogger(__name__)
Progress = Callable[[str, float], None]


def _noop(msg: str, frac: float) -> None:
    log.info("[%3d%%] %s", int(frac * 100), msg)


# ---------------------------------------------------------------- extraction
_LEADER_RE = re.compile(r"(?:\.\s?){6,}")


def _is_toc(text: str) -> bool:
    """Sommaire (lignes « Titre ........ 12 ») : contient tous les mots-clés mais aucune réponse."""
    return sum(bool(_LEADER_RE.search(line)) for line in text.splitlines()) >= 5


def extract_text_documents(pdf: Path) -> list[Document]:
    """Texte page par page via le lecteur LlamaIndex (métadonnées : source, page)."""
    docs = PyMuPDFReader().load_data(file_path=str(pdf))
    out = []
    for d in docs:
        if _is_toc(d.text):
            continue
        page = int(d.metadata.get("source", 0)) if str(d.metadata.get("source", "")).isdigit() else None
        out.append(Document(text=d.text, metadata={
            "source": pdf.name, "page": page, "type": "text"}))
    return out


_CAPTION_RE = re.compile(r"^\s*(Table|Tableau)\s+\d+\s*[:.].*", re.IGNORECASE | re.MULTILINE)


def _split_table(md: str, max_chars: int = 500) -> list[str]:
    """Découpe un long tableau par lignes, en répétant l'en-tête. Un passage par panne ou presque : dans un passage
    plus long, la panne cherchée est noyée parmi les autres (mesures dans la note technique, section 5)."""
    lines = md.strip().splitlines()
    header, rows = "\n".join(lines[:2]), lines[2:]
    parts, current, first_cell = [], [], ""
    for row in rows:
        cells = row.split("|")
        if current and len(header) + sum(map(len, current)) + len(row) > max_chars:
            parts.append(current)
            current = []
            if len(cells) > 2 and not cells[1].strip():  # cellule fusionnée : on rappelle sa valeur
                cells[1] = first_cell
                row = "|".join(cells)
        if len(cells) > 2 and cells[1].strip():
            first_cell = cells[1]
        current.append(row)
    parts.append(current)
    return ["\n".join([header, *p]) for p in parts]


_NUMERIC_RE = re.compile(r"[\d.,·\s×x*%-]*\d[\d.,·\s×x*%-]*")


def _join_lines(cell: str) -> str:
    """« Valves not seated or⏎incorrectly located.⏎Belts slipping. » : une phrase coupée est recollée, deux éléments
    distincts restent séparés par « / »."""
    out = ""
    for line in filter(None, (x.strip() for x in cell.replace("|", "/").splitlines())):
        out += (("" if not out else " " if line[0].islower() else " / ") + line)
    return out


def _clean_table(rows: list[list[str | None]]) -> list[list[str]]:
    """Cellules brutes de PyMuPDF (None = cellule fusionnée) → tableau régulier, en-tête sur la première ligne."""
    rows = [list(r) for r in rows if any((c or "").strip() for c in r)]
    if len(rows) < 2:
        return []
    # « BLEU⏎EN-DE EN-FR » sur deux colonnes fusionnées → « BLEU EN-DE », « BLEU EN-FR »
    head = rows[0]
    for i, cell in enumerate(head):
        span = 1
        while i + span < len(head) and head[i + span] is None:
            span += 1
        title, _, last = (cell or "").strip().rpartition("\n")
        if span > 1 and title and len(last.split()) == span:
            head[i:i + span] = [f"{title} {name}" for name in last.split()]
    # titre de page pris pour l'en-tête : la ligne suivante, mieux remplie, est le vrai en-tête
    if None in head and sum(bool(c) for c in rows[1]) > sum(bool(c) for c in head) and len(rows) > 2:
        rows = rows[1:]
    head = [" ".join((c or "").split()) for c in rows[0]]
    body: list[list[str]] = []
    for r in rows[1:]:
        filled: list[str] = []
        for i, c in enumerate(r):
            if c is None:  # fusion verticale (valeur du dessus), sinon horizontale (valeur de gauche)
                c = r[i - 1] if i and r[i - 1] is not None else body[-1][i] if body else ""
            filled.append(c)
        body.append(filled)
    # colonnes vides, ou répétées par une fusion : « PR » + « OBLÈME » → « PROBLÈME »
    keep: list[int] = []
    for i in range(len(head)):
        column = [r[i] for r in body]
        if not head[i] and not any(c.strip() for c in column):
            continue
        if keep and any(column) and column == [r[keep[-1]] for r in body]:
            head[keep[-1]] += head[i]
            continue
        keep.append(i)
    out = [[head[i] for i in keep]]
    for r in body:
        cells = [[x.strip() for x in r[i].splitlines() if x.strip()] for i in keep]
        n = len(cells[0])
        # plusieurs lignes dans une seule cellule, alignées sur une colonne de nombres : une ligne par valeur
        if n > 1 and all(len(c) == n for c in cells) and any(all(map(_NUMERIC_RE.fullmatch, c)) for c in cells):
            out += [list(x) for x in zip(*cells)]
        else:
            out.append([_join_lines(r[i]) for i in keep])
    return out


def _to_markdown(rows: list[list[str]]) -> str:
    lines = ["|" + "|".join(r) + "|" for r in rows]
    return "\n".join([lines[0], "|" + "---|" * len(rows[0]), *lines[1:]])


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
            rows = _clean_table(t.extract())
            md = _to_markdown(rows) if rows else ""
            if not md or _LEADER_RE.search(md):  # sommaire
                continue
            cap = captions[tno - 1] if captions and tno <= len(captions) else f"Tableau {tno}"
            for part in _split_table(md):
                out.append(Document(
                    text=f"{cap} (page {pno})\n{part}",
                    metadata={"source": pdf.name, "page": pno, "type": "table", "table_index": tno},
                ))
    doc.close()
    return out


def _sliced_figures(page: fitz.Page) -> list[tuple[fitz.Rect, set[int]]]:
    """Figures numérisées stockées en bandes horizontales empilées : renvoie (zone entière, xrefs des bandes)."""
    groups: list[tuple[fitz.Rect, set[int]]] = []
    for info in sorted(page.get_image_info(xrefs=True), key=lambda i: (round(i["bbox"][0]), i["bbox"][1])):
        r = fitz.Rect(info["bbox"])
        if groups:
            g, xrefs = groups[-1]
            if abs(g.x0 - r.x0) < 3 and abs(g.x1 - r.x1) < 3 and abs(r.y0 - g.y1) < 2:
                groups[-1] = (g | r, xrefs | {info["xref"]})
                continue
        groups.append((r, {info["xref"]}))
    return [(g, x) for g, x in groups if len(x) >= 3]


def extract_images(pdf: Path) -> list[dict]:
    """Images bitmap embarquées + rendu des figures vectorielles (zones de dessin) par page."""
    doc = fitz.open(str(pdf))
    out_dir = settings.image_dir / pdf.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    images, seen = [], set()

    for pno, page in enumerate(doc, start=1):
        page_text = page.get_text()
        # 1) images bitmap
        sliced = _sliced_figures(page)
        for n, (rect, _) in enumerate(sliced, start=1):
            path = out_dir / f"p{pno}_scan{n}.png"
            page.get_pixmap(clip=rect, dpi=150).save(str(path))
            images.append({"path": str(path), "page": pno, "context": page_text})
        slices = {x for _, xrefs in sliced for x in xrefs}
        # moins de 50 pt (1,8 cm) sur la page : pictogrammes et étiquettes « WARNING », pas des figures
        small = {i["xref"] for i in page.get_image_info(xrefs=True)
                 if min(i["bbox"][2] - i["bbox"][0], i["bbox"][3] - i["bbox"][1]) < 50}
        for img in page.get_images(full=True):
            xref = img[0]
            if xref in slices or xref in small:
                continue
            pix = fitz.Pixmap(doc, xref)
            if pix.width < settings.min_image_px or pix.height < settings.min_image_px:
                continue
            space = pix.colorspace.name if pix.colorspace else ""
            if not space or space.startswith(("DeviceN(1,", "Separation")):  # masque ou plaque d'impression
                continue
            if space not in ("DeviceRGB", "DeviceGray"):  # CMJN… : non enregistrable en PNG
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
        # la mémoire d'Ollama grossit à chaque image (11 Go après 35 images) : on le vide toutes les 10
        desc = models.caption_image(im["path"], im["context"], unload=i % 10 == 9) if caption else \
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

    vectors = embed.get_text_embedding_batch([n.get_content(MetadataMode.EMBED) for n in nodes], show_progress=True)
    for n, v in zip(nodes, vectors):
        n.embedding = v
    delete_source(pdf.name)  # seulement une fois les nouveaux vecteurs prêts
    text_store().add(nodes)

    progress("Écriture PGVector (images CLIP)…", 0.92)
    if image_nodes:
        image_store().add(image_nodes)

    progress("Indexation terminée.", 1.0)
    return {"pdf": pdf.name, "pages": len(text_docs), "text_chunks": len(nodes) - len(table_docs) - len(caption_docs),
            "tables": len(table_docs), "images": len(image_nodes)}
