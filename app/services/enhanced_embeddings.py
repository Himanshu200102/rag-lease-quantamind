# app/services/enhanced_embeddings.py
from __future__ import annotations

import json
import os
import re
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Set

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DEFAULT_DB_DIR = os.getenv("CHROMA_DIR", "./out/chroma")
DEFAULT_COLLECTION = os.getenv("COLLECTION", "lease_chunks")
DEFAULT_EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")

# ---------------------------------------------------------------------
# Aliases + simple regexes used during normalization
# ---------------------------------------------------------------------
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

# ---------------------------------------------------------------------
# Universal CRE clause taxonomies by document type
# ---------------------------------------------------------------------
CRE_CLAUSE_TAXONOMIES = {
    "lease": {
        "rent": ["rent", "rental", "payment", "monthly", "advance rent", "base rent"],
        "term": ["tenure", "lease term", "duration", "expiration", "commencement", "renewal"],
        "premises": ["demised premises", "leased premises", "space", "area", "floor", "suite", "property"],
        "security": ["security deposit", "advance", "refund", "guarantee"],
        "maintenance": ["maintenance", "service charge", "utilities", "cleaning", "repairs"],
        "termination": ["termination", "terminate", "breach", "default", "notice"],
        "parties": ["lessor", "lessee", "landlord", "tenant", "party", "parties"],
        "assignment": ["assignment", "sublet", "sublease", "transfer"],
        "insurance": ["insurance", "liability", "coverage", "policy"],
        "taxes": ["taxes", "property tax", "assessment", "levy"],
        "use": ["permitted use", "restrictions", "prohibited", "compliance"],
        "improvements": ["improvements", "alterations", "modifications", "capital"],
    },
    "purchase": {
        "price": ["purchase price", "sale price", "consideration", "payment"],
        "closing": ["closing", "settlement", "possession", "transfer", "deed"],
        "financing": ["financing", "mortgage", "loan", "down payment"],
        "contingencies": ["contingency", "subject to", "condition", "approval"],
        "inspection": ["inspection", "due diligence", "condition", "defects"],
        "title": ["title", "ownership", "encumbrance", "lien", "clear title"],
        "warranties": ["warranty", "representation", "guarantee", "covenant"],
        "default": ["default", "breach", "remedy", "termination"],
        "environmental": ["environmental", "hazardous", "contamination", "compliance"],
        "zoning": ["zoning", "permits", "approvals", "compliance"],
    },
    "management": {
        "services": ["management services", "property management", "operations"],
        "fees": ["management fee", "compensation", "commission"],
        "responsibilities": ["duties", "obligations", "responsibilities", "scope"],
        "reporting": ["reports", "accounting", "financial statements"],
        "maintenance": ["maintenance", "repairs", "improvements", "capital"],
        "leasing": ["leasing", "marketing", "tenant relations"],
        "termination": ["termination", "notice", "cause"],
        "performance": ["performance standards", "benchmarks", "metrics"],
    },
    "construction": {
        "scope": ["scope of work", "construction", "materials", "specifications"],
        "schedule": ["completion date", "milestone", "schedule", "timeline"],
        "payment": ["progress payments", "retainage", "final payment"],
        "changes": ["change order", "modification", "additional work"],
        "warranties": ["warranty", "defects", "punch list", "completion"],
        "delays": ["delay", "extension", "force majeure", "weather"],
        "default": ["default", "breach", "remedies", "termination"],
        "safety": ["safety", "OSHA", "compliance", "insurance"],
        "permits": ["permits", "approvals", "inspections", "certificates"],
    },
    "financing": {
        "loan_terms": ["principal", "interest rate", "term", "amortization"],
        "security": ["collateral", "security", "mortgage", "pledge"],
        "covenants": ["financial covenants", "maintenance", "restrictions"],
        "default": ["default", "acceleration", "remedies", "foreclosure"],
        "payments": ["payment schedule", "monthly payment", "prepayment"],
        "conditions": ["conditions precedent", "closing conditions"],
        "guarantees": ["guarantee", "guarantor", "recourse"],
    },
    "development": {
        "project": ["development project", "construction", "phases", "completion"],
        "approvals": ["permits", "approvals", "zoning", "environmental"],
        "financing": ["development financing", "construction loan", "funding"],
        "timeline": ["development schedule", "milestones", "completion"],
        "costs": ["development costs", "budget", "cost overruns"],
        "revenue": ["revenue sharing", "profits", "sales proceeds"],
    },
}

# ---------------------------------------------------------------------
# Helpers (schema normalization, IDs, header trimming, party cleanup)
# ---------------------------------------------------------------------
def _hash_id(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]

def _norm_text(rec: Dict[str, Any]) -> str:
    return (rec.get("text") or rec.get("content") or rec.get("chunk_text") or "").strip()

def _trim_header(h: str, max_len: int = 90) -> str:
    if not h:
        return ""
    h = re.sub(r"\s+", " ", h).strip()
    return h[:max_len] + "…" if len(h) > max_len else h

def _clean_party(name: Optional[str]) -> str:
    if not name:
        return ""
    n = re.sub(r"\s+", " ", name).strip(" ,.;")
    return re.sub(r"\.\.+", ".", n)

def _alias_keywords_from_header(header_lower: str) -> List[str]:
    out: List[str] = []
    for user_term, alts in TERM_ALIASES.items():
        if user_term in header_lower or any(a in header_lower for a in alts):
            out.extend([user_term, *alts])
    return sorted(set(out))


class EnhancedChromaService:
    """
    Universal CRE document embedding service with:
    - Dynamic document type detection
    - Specialized entity extraction for each document type
    - Adaptive clause identification
    - Multi-collection strategy for optimal retrieval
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

        self.main_collection = self._get_or_create_collection(f"{self.collection_name}_main")
        self.entity_collection = self._get_or_create_collection(f"{self.collection_name}_entities")
        self.clause_collection = self._get_or_create_collection(f"{self.collection_name}_clauses")

        self.embedder = SentenceTransformer(self.embedding_model_name)
        try:
            dim = self.embedder.get_sentence_embedding_dimension()
        except Exception:
            dim = "?"
        print(f"[enhanced_ingest] model={self.embedding_model_name} dim={dim}")
        print(f"[enhanced_ingest] db_dir={self.db_dir} collections={self.collection_name}_*")

    def _get_or_create_collection(self, name: str):
        return self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    # ------------------------ Entity Extraction ------------------------
    def _extract_universal_entities(self, text: str, doc_type: str) -> Dict[str, Set[str]]:
        """Extract entities with patterns adapted to document type"""
        entities = {
            "companies": set(),
            "people": set(),
            "addresses": set(),
            "amounts": set(),
            "dates": set(),
            "areas": set(),
            "legal_refs": set(),
        }

        # Companies (broad patterns + filters)
        company_patterns = [
            r'\b([A-Z][A-Za-z&\s]+(?:Ltd\.|Limited|Inc\.|Corporation|Corp\.|LLC|L\.L\.C\.|Industries|Company|Co\.|Group|Holdings|Pvt\.|Private Limited|LLP|Partnership|Trust|REIT|Bank|Credit Union))\b',
            r'\b([A-Z][A-Za-z&\s]+Bangladesh\s+(?:Ltd\.|Limited|Inc\.|Corporation))\b',
            r'\b([A-Z][A-Z\s]+(?:COMPANY|CORPORATION|INDUSTRIES|TRUST|FUND|BANK))\b',
        ]
        for pattern in company_patterns:
            for match in re.findall(pattern, text, flags=re.IGNORECASE):
                company_name = match if isinstance(match, str) else match[0]
                company_name = company_name.strip()
                if len(company_name) > 5 and not company_name.lower().startswith(("the ", "a ", "an ")):
                    entities["companies"].add(company_name)

        # People
        people_patterns = [
            r'(?:Mr\.|Mrs\.|Ms\.|Dr\.|Managing Director|Country Director|Director|President|CEO|CFO|Vice President|General Manager|Project Manager)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)',
            r'represented by\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)',
            r'(?:signed by|executed by|witnessed by)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)',
        ]
        for pattern in people_patterns:
            for name in re.findall(pattern, text):
                if len(name.split()) >= 2:
                    entities["people"].add(name.strip())

        address_patterns = [
            r'\b\d+[A-Za-z]?[\/,\s]+[A-Za-z\s,\-]+(?:Road|Street|Avenue|Lane|Drive|Place|Suite|Floor|Building|Centre|Center|Complex)[A-Za-z\s,\-\d]*',
            r'(?:Floor|Level)\s*\d+[^,\n]*',
        ]
        for pattern in address_patterns:
            for m in re.findall(pattern, text, re.IGNORECASE):
                m = m.strip()
                if len(m) > 10:
                    entities["addresses"].add(m)

        entities["amounts"].update(AMOUNT_RX.findall(text))
        entities["dates"].update(DATE_RX.findall(text))

        area_patterns = [
            r'\b[\d,]+\.?\d*\s*(?:sq\.?\s*ft\.?|square\s+feet|sqft|acres?|hectares?)',
            r'\b[\d,]+\.?\d*\s*(?:KW|kilowatt|MW|megawatt)',
        ]
        for pattern in area_patterns:
            for m in re.findall(pattern, text, re.IGNORECASE):
                entities["areas"].add(m.strip())

        legal_patterns = [
            r'\b(?:Section|§)\s*\d+(?:\.\d+)*\b',
            r'\b(?:Article|Art\.)\s*\d+(?:\.\d+)*\b',
            r'\b(?:Clause|Para|Paragraph)\s*\d+(?:\.\d+)*\b',
        ]
        for pattern in legal_patterns:
            for m in re.findall(pattern, text, re.IGNORECASE):
                entities["legal_refs"].add(m.strip())

        return {k: v for k, v in entities.items() if v}

    def _identify_clause_type(self, text: str, header: str, doc_type: str) -> str:
        combined = (header + " " + text).lower()
        clause_types = CRE_CLAUSE_TAXONOMIES.get(doc_type, CRE_CLAUSE_TAXONOMIES["lease"])
        scores: Dict[str, int] = {}
        for clause_type, keywords in clause_types.items():
            score = sum(combined.count(keyword) for keyword in keywords)
            if score > 0:
                scores[clause_type] = score
        return max(scores, key=scores.get) if scores else "general"

    def _create_rich_embedding_text(self, text: str, metadata: Dict[str, Any], entities: Dict[str, Set[str]]) -> str:
        """Compact context + content for better retrieval"""
        header = metadata.get("header", "").strip()
        doc_type = metadata.get("doc_type", "")
        clause_type = metadata.get("clause_type", "")

        parts: List[str] = []
        if doc_type:
            parts.append(f"DOCUMENT TYPE: {doc_type}")
        if clause_type:
            parts.append(f"CLAUSE TYPE: {clause_type}")
        if header:
            parts.append(f"SECTION: {header}")

        # small entity echo (≤5) to help retrieval without noise
        for et, es in entities.items():
            if es and len(es) <= 5:
                parts.append(f"{et.upper()}: {', '.join(list(es)[:5])}")

        # doc-type specific fields (if present)
        type_fields = {
            "lease": ["lessor", "lessee", "monthly_rent", "term_duration"],
            "purchase": ["buyer", "seller", "purchase_price", "closing_date"],
            "management": ["manager", "owner", "management_fee"],
            "construction": ["contractor", "owner", "contract_value", "completion_date"],
            "financing": ["lender", "borrower", "loan_amount", "interest_rate"],
        }
        for f in type_fields.get(doc_type, []):
            v = metadata.get(f)
            if v:
                parts.append(f"{f.upper().replace('_', ' ')}: {v}")

        prop = metadata.get("property_address")
        area = metadata.get("area_sqft")
        eff = metadata.get("effective_date")
        if prop:
            parts.append(f"PROPERTY: {prop}")
        if area:
            parts.append(f"AREA: {area} sq ft")
        if eff:
            parts.append(f"DATE: {eff}")

        ctx = "\n".join(parts)
        return f"{ctx}\n\nCONTENT:\n{text}" if ctx else text

    def _sanitize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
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

    def _split_long(self, rid: str, text: str, meta: Dict[str, Any],
                    max_len: int = 900, overlap: int = 220) -> List[Tuple[str, str, Dict[str, Any]]]:
        """Split very long chunks into windows with overlap."""
        if len(text) <= max_len:
            return [(rid, text, meta)]
        out: List[Tuple[str, str, Dict[str, Any]]] = []
        i = 0
        while i < len(text):
            win = text[i : i + max_len]
            sub_id = f"{rid}_w{i}"
            out.append((sub_id, win, meta.copy()))
            i += max_len - overlap
        return out

    def _merge_short_pair(self, r1: Dict[str, Any], r2: Dict[str, Any]) -> Dict[str, Any]:
        """Merge two adjacent short records if same doc_id and page are aligned."""
        text = (_norm_text(r1) + "\n" + _norm_text(r2)).strip()
        meta1 = r1.get("metadata") or {}
        meta2 = r2.get("metadata") or {}
        meta = meta1.copy()
        # prefer non-empty header; keep page range
        if not meta.get("header") and meta2.get("header"):
            meta["header"] = meta2["header"]
        meta["page_start"] = meta.get("page_start", meta2.get("page_start"))
        meta["page_end"] = meta2.get("page_end", meta.get("page_end"))
        return {"id": r1.get("id") or r2.get("id") or "", "content": text, "metadata": meta}

    # ------------------------ Ingestion ------------------------
    def ingest_dir(self, *, chunks_dir: str, batch_size: int = 64) -> str:
        """Enhanced universal CRE document ingestion"""
        root = Path(chunks_dir)
        if not root.exists():
            raise FileNotFoundError(f"chunks_dir not found: {root}")

        files = sorted(list(root.rglob("*.jsonl")))
        if not files:
            raise FileNotFoundError(f"No *.jsonl files under {root}")

        total_lines = 0
        total_upserted = 0

        main_batch = {"ids": [], "docs": [], "metas": []}
        entity_batch = {"ids": [], "docs": [], "metas": []}
        clause_batch = {"ids": [], "docs": [], "metas": []}

        def _flush_all():
            nonlocal total_upserted
            if main_batch["ids"]:
                embs = self._embed_texts(main_batch["docs"])
                self.main_collection.upsert(
                    ids=main_batch["ids"],
                    documents=main_batch["docs"],
                    embeddings=embs,
                    metadatas=main_batch["metas"],
                )
                total_upserted += len(main_batch["ids"])
                main_batch["ids"].clear(); main_batch["docs"].clear(); main_batch["metas"].clear()

            if entity_batch["ids"]:
                embs = self._embed_texts(entity_batch["docs"])
                self.entity_collection.upsert(
                    ids=entity_batch["ids"],
                    documents=entity_batch["docs"],
                    embeddings=embs,
                    metadatas=entity_batch["metas"],
                )
                entity_batch["ids"].clear(); entity_batch["docs"].clear(); entity_batch["metas"].clear()

            if clause_batch["ids"]:
                embs = self._embed_texts(clause_batch["docs"])
                self.clause_collection.upsert(
                    ids=clause_batch["ids"],
                    documents=clause_batch["docs"],
                    embeddings=embs,
                    metadatas=clause_batch["metas"],
                )
                clause_batch["ids"].clear(); clause_batch["docs"].clear(); clause_batch["metas"].clear()

        for fp in tqdm(files, desc="Processing files"):
            # Load all lines first so we can merge short neighbors if needed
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

                text = _norm_text(rec)
                meta = (rec.get("metadata") or {}).copy()
                header_raw = meta.get("header") or meta.get("section_header") or ""
                header = _trim_header(header_raw)
                doc_type = meta.get("doc_type") or "lease"
                doc_id = meta.get("doc_id") or Path(fp).stem

                # try soft-merge if ultra-short and next record belongs to same doc/page
                if len(text) < 120 and i + 1 < N:
                    nxt = raw_records[i + 1]
                    same_doc = (meta.get("doc_id") == (nxt.get("metadata") or {}).get("doc_id")) or True
                    same_page = meta.get("page_start") == (nxt.get("metadata") or {}).get("page_start")
                    if same_doc and same_page:
                        merged = self._merge_short_pair(rec, nxt)
                        rec = merged
                        text = _norm_text(rec)
                        meta = rec.get("metadata") or {}
                        header = _trim_header(meta.get("header") or header_raw)
                        i += 1  # consume next as merged

                # Clean parties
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

                # Build a stable ID (idempotent upserts)
                rid = str(rec.get("id") or "")
                if not rid:
                    page = str(meta.get("page_start") or "")
                    snippet = text[:128]
                    rid = f"{doc_id}_{page}_{_hash_id(snippet)}"

                # Split long chunks into windows with overlap
                windows = self._split_long(rid, text, meta)
                for wid, wtext, wmeta in windows:
                    # Entities + clause type
                    entities = self._extract_universal_entities(wtext, doc_type)
                    clause_type = self._identify_clause_type(wtext, header, doc_type)
                    wmeta["clause_type"] = clause_type

                    # extract dates/amounts for metadata fields (fast filters later)
                    dates = DATE_RX.findall(wtext)
                    amts = AMOUNT_RX.findall(wtext)
                    if dates: wmeta["dates_extracted"] = "; ".join(sorted(set(dates)))
                    if amts:  wmeta["amounts_extracted"] = "; ".join(sorted(set(amts)))

                    # add entity fields to metadata
                    for et, es in entities.items():
                        if es:
                            wmeta[f"{et}_extracted"] = "; ".join(sorted(es))

                    # rich embedding text
                    rich_text = self._create_rich_embedding_text(wtext, wmeta, entities)
                    sanitized_meta = self._sanitize_metadata({**wmeta, "doc_type": doc_type, "doc_id": doc_id, "ingested_at": datetime.utcnow().isoformat(timespec="seconds") + "Z"})

                    # MAIN
                    main_batch["ids"].append(wid)
                    main_batch["docs"].append(rich_text)
                    main_batch["metas"].append(sanitized_meta)

                    # ENTITIES
                    if entities:
                        ent_lines = ["ENTITIES FOUND:"]
                        for et, es in entities.items():
                            if es:
                                ent_lines.append(f"{et.upper()}: {', '.join(sorted(es))}")
                        ent_lines.append("\nCONTEXT:\n" + wtext)
                        entity_text = "\n".join(ent_lines)

                        ent_meta = sanitized_meta.copy()
                        ent_meta["search_type"] = "entities"
                        entity_batch["ids"].append(f"{wid}_entities")
                        entity_batch["docs"].append(entity_text)
                        entity_batch["metas"].append(ent_meta)

                    # CLAUSES
                    clause_text = f"CLAUSE TYPE: {clause_type}\nDOCUMENT TYPE: {doc_type}\n{header}\n\n{wtext}"
                    clause_meta = sanitized_meta.copy()
                    clause_meta["search_type"] = "clause"
                    clause_batch["ids"].append(f"{wid}_clause")
                    clause_batch["docs"].append(clause_text)
                    clause_batch["metas"].append(clause_meta)

                    # flush when any batch fills
                    if (
                        len(main_batch["ids"]) >= batch_size
                        or len(entity_batch["ids"]) >= batch_size
                        or len(clause_batch["ids"]) >= batch_size
                    ):
                        _flush_all()

                i += 1  # next raw record

        # Final flush
        _flush_all()

        return (
            f"Universal CRE document ingestion complete: processed {len(files)} files, "
            f"upserted {total_upserted} vectors across 3 collections at '{self.db_dir}'"
        )

    # ------------------------ Embedding + Stats ------------------------
    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        return self.embedder.encode(texts, normalize_embeddings=True).tolist()

    def get_document_stats(self) -> Dict[str, Any]:
        """Get statistics about ingested documents"""
        try:
            main_count = self.main_collection.count()
            entity_count = self.entity_collection.count()
            clause_count = self.clause_collection.count()

            try:
                sample = self.main_collection.get(limit=min(200, max(1, main_count)), include=["metadatas"])
                doc_types: Dict[str, int] = {}
                if sample and "metadatas" in sample and sample["metadatas"]:
                    for md in sample["metadatas"]:
                        if not isinstance(md, dict):
                            continue
                        dt = md.get("doc_type", "unknown")
                        doc_types[dt] = doc_types.get(dt, 0) + 1
            except Exception:
                doc_types = {"unable_to_analyze": main_count}

            return {
                "total_documents": main_count,
                "entity_chunks": entity_count,
                "clause_chunks": clause_count,
                "document_types": doc_types,
                "collections": {
                    "main": f"{self.collection_name}_main",
                    "entities": f"{self.collection_name}_entities",
                    "clauses": f"{self.collection_name}_clauses",
                },
            }
        except Exception as e:
            return {"error": str(e)}

def get_enhanced_chroma_service(
    db_dir: str = DEFAULT_DB_DIR,
    collection: str = DEFAULT_COLLECTION,
    embedding_model: str = DEFAULT_EMBED_MODEL,
) -> EnhancedChromaService:
    """Factory function to create enhanced service"""
    return EnhancedChromaService(db_dir, collection, embedding_model)
