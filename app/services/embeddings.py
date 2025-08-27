# app/services/embeddings.py
from __future__ import annotations

import json
import os
import re
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DEFAULT_DB_DIR = os.getenv("CHROMA_DIR", "./out/chroma")
DEFAULT_COLLECTION = os.getenv("COLLECTION", "lease_chunks")
DEFAULT_EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")

# ---------- Aliases / Regex helpers ----------
TERM_ALIASES = {
    "effective date": ["commencement date", "start date", "date of commencement"],
    "lease term": ["tenure", "term", "duration"],
    "end date": ["expiration date", "expiry date"],
    "rent": ["base rent", "monthly rent", "lease rent"],
    "security deposit": ["refundable deposit", "deposit", "security money"],
}

IMPORTANT_HEADERS = {
    "TENURE", "TERM", "COMMENCEMENT", "EXPIRATION",
    "RENT", "PAYMENT", "SECURITY", "DEPOSIT",
    "TERMINATION", "NOTICE",
}

DATE_RX = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},?\s+\d{4}|"
    r"\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})\b",
    re.IGNORECASE,
)
AMOUNT_RX = re.compile(
    r"(?:Tk\.?|BDT|USD|US\$|\$|EUR|€|GBP|£)\s?[\d,]+(?:\.\d+)?|\b[\d,]+(?:\.\d+)?\s*(?:taka|bdt|usd|dollars?|euros?|gbp|pounds?)\b",
    re.IGNORECASE,
)

def _hash_id(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]

def _norm_text(rec: Dict[str, Any]) -> str:
    return (rec.get("text") or rec.get("content") or rec.get("chunk_text") or "").strip()

def _trim_header(h: str, max_len: int = 90) -> str:
    if not h:
        return ""
    h = re.sub(r"\s+", " ", h).strip()
    return h[:max_len] + "…" if len(h) > max_len else h

def _clean_party(name: str | None) -> str:
    if not name:
        return ""
    n = re.sub(r"\s+", " ", name).strip(" ,.;")
    return re.sub(r"\.\.+", ".", n)

def _alias_keywords_from_header(header_lower: str) -> List[str]:
    out: List[str] = []
    for user_term, alts in TERM_ALIASES.items():
        if user_term in header_lower or any(a in header_lower for a in alts):
            out.extend([user_term, *alts])
    # keep stable ordering
    return sorted(set(out))

def _sanitize_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    sanitized: Dict[str, Any] = {}
    for k, v in metadata.items():
        if v is None:
            sanitized[k] = None
        elif isinstance(v, (str, int, float, bool)):
            sanitized[k] = v
        elif isinstance(v, (list, set, tuple)):
            sanitized[k] = "; ".join(str(x) for x in v) if v else ""
        else:
            sanitized[k] = str(v)
    return sanitized

def _split_long(rid: str, text: str, meta: Dict[str, Any],
                max_len: int = 900, overlap: int = 220) -> List[tuple[str, str, Dict[str, Any]]]:
    """Split very long chunks into windows with overlap."""
    if len(text) <= max_len:
        return [(rid, text, meta)]
    out: List[tuple[str, str, Dict[str, Any]]] = []
    i = 0
    while i < len(text):
        win = text[i : i + max_len]
        sub_id = f"{rid}_w{i}"
        out.append((sub_id, win, meta.copy()))
        i += max_len - overlap
    return out

def _merge_short_pair(r1: Dict[str, Any], r2: Dict[str, Any]) -> Dict[str, Any]:
    """Merge two adjacent short records if page/doc look aligned."""
    text = (_norm_text(r1) + "\n" + _norm_text(r2)).strip()
    meta1 = r1.get("metadata") or {}
    meta2 = r2.get("metadata") or {}
    meta = meta1.copy()
    if not meta.get("header") and meta2.get("header"):
        meta["header"] = meta2["header"]
    meta["page_start"] = meta.get("page_start", meta2.get("page_start"))
    meta["page_end"] = meta2.get("page_end", meta.get("page_end"))
    return {"id": r1.get("id") or r2.get("id") or "", "content": text, "metadata": meta}

class ChromaService:
    """
    Simple ingestion helper:
      - Reads *.jsonl chunk files produced by your chunker
      - Normalizes fields and lightly balances chunk sizes
      - Builds an embedding string: header + text + a few key metadata fields
      - Upserts into a Chroma collection (idempotently if IDs repeat)
    """

    def __init__(
        self,
        db_dir: str = DEFAULT_DB_DIR,
        collection: str = DEFAULT_COLLECTION,
        embedding_model: str = DEFAULT_EMBED_MODEL,
    ) -> None:
        self.db_dir = db_dir
        self.collection_name = collection
        self.embedding_model_name = embedding_model

        self.client = chromadb.PersistentClient(
            path=self.db_dir,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        self.embedder = SentenceTransformer(self.embedding_model_name)
        try:
            dim = self.embedder.get_sentence_embedding_dimension()
        except Exception:
            dim = "?"
        print(f"[ingest] model={self.embedding_model_name} dim={dim}")
        print(f"[ingest] db_dir={self.db_dir} collection={self.collection_name}")

    # -------- Public API --------
    def ingest_dir(self, *, chunks_dir: str, batch_size: int = 128) -> str:
        """
        Read all *.jsonl files under chunks_dir and upsert to Chroma in batches.
        Each line should be a dict with keys: id (optional), content/text, metadata.
        """
        root = Path(chunks_dir)
        if not root.exists():
            raise FileNotFoundError(f"chunks_dir not found: {root}")

        files = sorted(list(root.rglob("*.jsonl")))
        if not files:
            raise FileNotFoundError(f"No *.jsonl files under {root}")

        total_lines = 0
        total_upserted = 0

        ids_batch: List[str] = []
        docs_batch: List[str] = []
        metas_batch: List[Dict[str, Any]] = []

        def _flush() -> int:
            nonlocal ids_batch, docs_batch, metas_batch, total_upserted
            if not ids_batch:
                return 0
            embs = self._embed_texts(docs_batch)
            self.collection.upsert(
                ids=ids_batch,
                documents=docs_batch,
                embeddings=embs,
                metadatas=metas_batch,
            )
            count = len(ids_batch)
            total_upserted += count
            ids_batch.clear(); docs_batch.clear(); metas_batch.clear()
            return count

        for fp in files:
            # load file first to allow merging short neighbors
            raw_records: List[Dict[str, Any]] = []
            with fp.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        raw_records.append(rec)
                    except Exception:
                        continue

            i = 0
            N = len(raw_records)
            while i < N:
                rec = raw_records[i]
                total_lines += 1

                # normalize base fields
                text = _norm_text(rec)
                meta = (rec.get("metadata") or {}).copy()
                header_raw = meta.get("header") or meta.get("section_header") or ""
                header = _trim_header(header_raw)
                doc_id = meta.get("doc_id") or Path(fp).stem

                # soft-merge ultra short chunks with the next same-page record
                if len(text) < 120 and i + 1 < N:
                    nxt = raw_records[i + 1]
                    same_doc = (meta.get("doc_id") == (nxt.get("metadata") or {}).get("doc_id")) or True
                    same_page = meta.get("page_start") == (nxt.get("metadata") or {}).get("page_start")
                    if same_doc and same_page:
                        merged = _merge_short_pair(rec, nxt)
                        rec = merged
                        text = _norm_text(rec)
                        meta = rec.get("metadata") or {}
                        header = _trim_header(meta.get("header") or header_raw)
                        i += 1  # consume the next one

                # parties cleanup
                if "lessor" in meta:
                    meta["lessor"] = _clean_party(meta.get("lessor"))
                if "lessee" in meta:
                    meta["lessee"] = _clean_party(meta.get("lessee"))

                # header priority + alias keywords
                HUP = (header or "").upper()
                header_priority = 1 if any(k in HUP for k in IMPORTANT_HEADERS) else 0
                alias_keywords = _alias_keywords_from_header((header or "").lower())
                meta["header"] = header
                meta["header_priority"] = header_priority
                if alias_keywords:
                    meta["alias_keywords"] = "; ".join(alias_keywords)

                # stable ID if missing
                rid = str(rec.get("id") or "")
                if not rid:
                    page = str(meta.get("page_start") or "")
                    snippet = text[:128]
                    rid = f"{doc_id}_{page}_{_hash_id(snippet)}"

                # split very long windows to improve embedding quality
                windows = _split_long(rid, text, meta)
                for wid, wtext, wmeta in windows:
                    # enrich metadata with quick extractors
                    dates = DATE_RX.findall(wtext)
                    amts = AMOUNT_RX.findall(wtext)
                    if dates: wmeta["dates_extracted"] = "; ".join(sorted(set(dates)))
                    if amts:  wmeta["amounts_extracted"] = "; ".join(sorted(set(amts)))

                    # build compact embedding string (header + content + key fields)
                    lessor = wmeta.get("lessor") or ""
                    lessee = wmeta.get("lessee") or ""
                    eff = wmeta.get("effective_date") or ""
                    term = wmeta.get("term_duration") or ""
                    clause_type = wmeta.get("clause_type") or ""

                    meta_snips = []
                    if lessor: meta_snips.append(f"LESSOR: {lessor}")
                    if lessee: meta_snips.append(f"LESSEE: {lessee}")
                    if eff:    meta_snips.append(f"EFFECTIVE DATE: {eff}")
                    if term:   meta_snips.append(f"TERM: {term}")
                    if clause_type: meta_snips.append(f"CLAUSE: {clause_type}")

                    doc_for_embedding = "\n".join(
                        s for s in [header, wtext, "\n".join(meta_snips)] if s
                    )

                    if not doc_for_embedding:
                        continue

                    # sanitize metadata for Chroma
                    safe_meta = _sanitize_metadata(
                        {**wmeta, "doc_id": doc_id, "ingested_at": datetime.utcnow().isoformat(timespec="seconds") + "Z"}
                    )

                    ids_batch.append(wid)
                    docs_batch.append(doc_for_embedding)
                    metas_batch.append(safe_meta)

                    if len(ids_batch) >= batch_size:
                        _flush()

                i += 1  # next raw record

        _flush()

        return (
            f"OK: processed {len(files)} files; upserted {total_upserted} vectors into "
            f"collection '{self.collection_name}' at '{self.db_dir}'"
        )

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        return self.embedder.encode(texts, normalize_embeddings=True).tolist()
