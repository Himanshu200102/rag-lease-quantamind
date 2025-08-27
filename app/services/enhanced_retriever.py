# app/services/enhanced_retriever.py
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple, Set
import numpy as np
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import re
from collections import defaultdict
import logging

# Configuration
try:
    from app.core.config import settings
    CHROMA_DIR = getattr(settings, "CHROMA_DIR", "./out/chroma")
    COLLECTION_NAME = getattr(settings, "COLLECTION", "lease_chunks")
    EMBEDDING_MODEL = getattr(settings, "EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
except Exception:
    CHROMA_DIR = "./out/chroma"
    COLLECTION_NAME = "lease_chunks"
    EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

# ---- Domain aliasing for expansions & intent ----
TERM_ALIASES: Dict[str, List[str]] = {
    "effective date": ["commencement date", "start date", "date of commencement"],
    "lease term": ["tenure", "term", "duration"],
    "end date": ["expiration date", "expiry date"],
    "rent": ["base rent", "monthly rent", "lease rent"],
    "security deposit": ["refundable deposit", "deposit", "security money"],
}

INTENT_KEYWORDS = {
    "entity": ["company", "companies", "party", "parties", "lessor", "lessee", "who"],
    "term": ["term", "tenure", "commencement", "effective", "expiration", "expiry", "end date", "start date", "when"],
    "financial": ["rent", "payment", "amount", "price", "cost", "deposit", "security", "service charge", "monthly"],
    "maintenance": ["maintenance", "utilities", "repair", "cleaning", "service charge"],
    "security": ["security deposit", "deposit", "guarantee"],
    "termination": ["termination", "terminate", "notice", "default", "breach"],
}

IMPORTANT_HEADERS = {
    "TENURE", "TERM", "COMMENCEMENT", "EXPIRATION",
    "RENT", "PAYMENT", "SECURITY", "DEPOSIT",
    "TERMINATION", "NOTICE",
}

# Global embedder instance
_embedder: Optional[SentenceTransformer] = None

def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
        print(f"[enhanced_retriever] loaded {EMBEDDING_MODEL}")
    return _embedder

def _get_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )

def _strip_variant_suffix(cid: str) -> str:
    # remove _entities / _clause / window suffixes for dedupe grouping
    base = cid.replace("_entities", "").replace("_clause", "")
    base = re.sub(r"_w\d+$", "", base)
    return base

def _infer_intents(q: str) -> Set[str]:
    ql = q.lower()
    intents: Set[str] = set()
    for tag, kws in INTENT_KEYWORDS.items():
        if any(k in ql for k in kws):
            intents.add(tag)
    return intents or {"general"}

class EnhancedRetriever:
    """
    Multi-strategy retrieval system that:
    1. Expands queries with synonyms and variations
    2. Searches across multiple specialized collections
    3. Uses advanced ranking and re-ranking
    4. Provides comprehensive context building
    """
    
    def __init__(self, collection_prefix: str = COLLECTION_NAME):
        self.client = _get_client()
        self.embedder = _get_embedder()
        self.collection_prefix = collection_prefix
        
        # Get all collections
        self.main_collection = self._get_collection(f"{collection_prefix}_main")
        self.entity_collection = self._get_collection(f"{collection_prefix}_entities")
        self.clause_collection = self._get_collection(f"{collection_prefix}_clauses")
        
        # Baseline expansions (kept, plus aliasing below)
        self.query_expansions = {
            "company": ["companies", "corporation", "firm", "organization", "business", "entity", "lessor", "lessee", "party"],
            "parties": ["lessor", "lessee", "company", "companies", "entity", "entities", "organization"],
            "rent": ["rental", "payment", "monthly payment", "lease payment", "amount", "cost", "base rent"],
            "term": ["duration", "period", "tenure", "lease term", "expiry", "expiration", "commencement"],
            "space": ["premises", "area", "floor", "suite", "demised premises", "property"],
            "date": ["dates", "when", "time", "period", "effective date", "commencement"],
            "amount": ["money", "cost", "price", "payment", "sum", "charge", "fee"],
            "maintenance": ["service", "upkeep", "repair", "cleaning", "utilities"],
        }
    
    def _get_collection(self, name: str):
        try:
            return self.client.get_collection(name=name)
        except Exception as e:
            print(f"Warning: Collection {name} not found: {e}")
            return None
    
    def _expand_query(self, query: str) -> List[str]:
        """Generate query variations and domain-aware expansions"""
        base = [query]
        ql = query.lower()

        # Expand by simple keyword replacement (existing behavior)
        for key, expansions in self.query_expansions.items():
            if key in ql:
                for exp in expansions:
                    if exp not in ql:
                        base.append(ql.replace(key, exp))

        # Domain alias expansions (effective→commencement, etc.)
        for user_term, alts in TERM_ALIASES.items():
            if user_term in ql:
                for a in alts:
                    base.append(ql.replace(user_term, a))
                    base.append(f"{ql} {a}")
            else:
                # if user didn't use the canonical label but did use an alias, add the canonical
                for a in alts:
                    if a in ql:
                        base.append(ql.replace(a, user_term))
                        base.append(f"{ql} {user_term}")

        # Entity/contract decorations
        base.append(f"entities and parties: {ql}")
        base.append(f"contract details: {ql}")

        # Question punctuation & counting variants
        if not ql.endswith("?"):
            base.append(f"{ql}?")
        if "how many" not in ql and ("companies" in ql or "parties" in ql):
            base.append(f"how many {ql}")
            base.append(f"list all {ql}")
            base.append(f"count of {ql}")

        # de-dup while preserving order
        seen = set()
        out: List[str] = []
        for q in base:
            if q not in seen:
                seen.add(q)
                out.append(q)
        return out
    
    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        return self.embedder.encode(texts, normalize_embeddings=True).tolist()
    
    def _score_from_distance(self, distance: float) -> float:
        # Chroma cosine distance ~ [0,2]; convert to (0,1] similarity-ish
        return 1.0 / (1.0 + float(distance))
    
    def _search_collection(self, collection, queries: List[str], k: int, 
                          where: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """Search a single collection with multiple queries"""
        if not collection:
            return []
        
        all_results: List[Dict[str, Any]] = []
        seen_ids: Set[str] = set()
        
        for q in queries:
            try:
                qvec = self._embed_texts([q])[0]
                kwargs = {
                    "query_embeddings": [qvec],
                    "n_results": min(k * 2, 100),  # retrieve wider set
                    "include": ["documents", "metadatas", "distances", "embeddings"],
                }
                if where:
                    kwargs["where"] = where
                res = collection.query(**kwargs)

                docs = res.get("documents", [[]])[0]
                metas = res.get("metadatas", [[]])[0]
                ids = res.get("ids", [[]])[0]
                dists = res.get("distances", [[]])[0]
                embs = res.get("embeddings", [[]])[0]

                for _id, _doc, _dist, _meta, _emb in zip(ids, docs, dists, metas, embs):
                    if _id in seen_ids:
                        continue
                    # robust guard if embedding missing
                    if _emb is None or (isinstance(_emb, list) and len(_emb) == 0):
                        _emb = []
                    all_results.append({
                        "id": _id,
                        "text": _doc or "",
                        "score": self._score_from_distance(_dist),
                        "metadata": _meta or {},
                        "embedding": _emb,
                        "query_used": q,
                    })
                    seen_ids.add(_id)

            except Exception as e:
                logging.warning(f"Search failed for query '{q}': {e}")
                continue
        
        # Sort by initial score, keep generous cut
        all_results.sort(key=lambda x: x["score"], reverse=True)
        return all_results[: k * 2]
    
    def _rerank_by_query_intent(self, results: List[Dict[str, Any]], original_query: str) -> List[Dict[str, Any]]:
        """Re-rank results based on query intent and metadata signals"""
        ql = original_query.lower()
        intents = _infer_intents(ql)

        # precompute for alias matches
        alias_terms = set()
        for user_term, alts in TERM_ALIASES.items():
            if user_term in ql:
                alias_terms.update([user_term, *alts])
            for a in alts:
                if a in ql:
                    alias_terms.update([user_term, *alts])

        for r in results:
            boost = 0.0
            md = r.get("metadata", {}) or {}
            text = (r.get("text") or "").lower()

            # Header priority (from ingest)
            hp = md.get("header_priority")
            if isinstance(hp, (int, float)) and hp == 1:
                boost += 0.10

            # Alias keyword resonance
            ak = md.get("alias_keywords", "")  # semicolon-separated string
            if ak:
                for t in alias_terms:
                    if t.lower() in ak.lower():
                        boost += 0.06
                        break

            # Intent-specific boosts
            clause_type = (md.get("clause_type") or "").lower()

            if "entity" in intents:
                if any(md.get(k) for k in ["companies_extracted", "lessor", "lessee", "people_extracted"]):
                    boost += 0.30
                if md.get("search_type") == "entities":
                    boost += 0.20

            if "term" in intents:
                if clause_type == "term":
                    boost += 0.25
                if md.get("dates_extracted"):
                    boost += 0.18
                if any(k in text for k in ["commencement", "effective date", "expiration", "expiry"]):
                    boost += 0.10

            if "financial" in intents:
                if clause_type in ("financial", "rent", "security"):
                    boost += 0.25
                if md.get("amounts_extracted"):
                    boost += 0.18
                if any(k in text for k in ["rent", "payment", "deposit", "service charge", "tk", "usd", "$"]):
                    boost += 0.10

            if "maintenance" in intents and clause_type == "maintenance":
                boost += 0.2
            if "security" in intents and clause_type == "security":
                boost += 0.2
            if "termination" in intents and clause_type == "termination":
                boost += 0.2

            # Small textual presence check for direct keyword hits
            for kw in ["lessor", "lessee", "rent", "term", "commencement", "expiration"]:
                if kw in ql and kw in text:
                    boost += 0.05

            r["score"] = min(1.0, r["score"] + boost)

        results.sort(key=lambda x: x["score"], reverse=True)
        return results
    
    def _advanced_mmr(self, query_vec: np.ndarray, results: List[Dict[str, Any]], 
                     k: int, lambda_mult: float = 0.6) -> List[Dict[str, Any]]:
        """Advanced MMR with diversity and relevance balancing"""
        if len(results) <= k:
            return results

        # Filter to items that actually have embeddings
        valid_idx = [i for i, r in enumerate(results) if isinstance(r.get("embedding"), (list, np.ndarray)) and len(r.get("embedding")) > 0]
        if not valid_idx:
            return results[:k]

        V = np.array([results[i]["embedding"] for i in valid_idx], dtype=np.float32)
        if V.size == 0:
            return results[:k]

        # normalize
        def _norm(A: np.ndarray) -> np.ndarray:
            n = np.linalg.norm(A, axis=-1, keepdims=True) + 1e-12
            return A / n

        q = _norm(query_vec.reshape(1, -1))[0]
        Vn = _norm(V)
        rel = Vn @ q  # cosine similarity

        selected_local: List[int] = []
        remaining_local = list(range(len(valid_idx)))

        while len(selected_local) < min(k, len(valid_idx)) and remaining_local:
            if not selected_local:
                best = remaining_local[int(np.argmax(rel[remaining_local]))]
            else:
                sims_to_sel = Vn[remaining_local] @ Vn[selected_local].T
                max_sim = sims_to_sel.max(axis=1) if sims_to_sel.size else np.zeros(len(remaining_local))
                mmr_scores = lambda_mult * rel[remaining_local] - (1 - lambda_mult) * max_sim
                best = remaining_local[int(np.argmax(mmr_scores))]
            selected_local.append(best)
            remaining_local.remove(best)

        # map back to original result indices
        selected_indices = [valid_idx[i] for i in selected_local]

        # If we selected fewer than k due to missing embeddings, pad with top-scoring leftovers
        if len(selected_indices) < k:
            taken = set(selected_indices)
            for i in range(len(results)):
                if len(selected_indices) >= k:
                    break
                if i not in taken:
                    selected_indices.append(i)

        return [results[i] for i in selected_indices[:k]]
    
    def _merge_and_deduplicate(self, result_sets: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """Merge results from different collections and deduplicate"""
        seen_keys: Set[str] = set()
        merged: List[Dict[str, Any]] = []
        
        # Flatten all results
        all_results: List[Dict[str, Any]] = []
        for rs in result_sets:
            all_results.extend(rs)
        
        # Sort by score
        all_results.sort(key=lambda x: x["score"], reverse=True)
        
        for r in all_results:
            # Prefer dedupe by variant-less id; fallback to text hash of first 200 chars
            base_id = _strip_variant_suffix(r["id"])
            key = base_id or str(hash((r["text"] or "")[:200]))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            merged.append(r)
        
        return merged
    
    def _build_enhanced_context(self, chunks: List[Dict[str, Any]], 
                               max_chars: int = 15000) -> Tuple[str, List[Dict[str, Any]]]:
        """Build comprehensive context with better organization"""
        pieces: List[str] = []
        sources: List[Dict[str, Any]] = []
        total_chars = 0
        
        # Group by document base id
        by_doc = defaultdict(list)
        for chunk in chunks:
            original_id = _strip_variant_suffix(chunk["id"])
            doc_id = chunk.get("metadata", {}).get("doc_id") or original_id.split("_")[0]
            by_doc[doc_id].append(chunk)
        
        # Sort by page/chunk if present
        for doc_id, doc_chunks in by_doc.items():
            doc_chunks.sort(key=lambda x: (
                x.get("metadata", {}).get("page_start", 0),
                x.get("metadata", {}).get("chunk_index", 0)
            ))
            for chunk in doc_chunks:
                if total_chars >= max_chars:
                    break
                md = chunk.get("metadata", {}) or {}
                header = (md.get("header") or "").strip()
                page_start = md.get("page_start")
                page_end = md.get("page_end", page_start)
                clause_type = md.get("clause_type", "")
                search_type = md.get("search_type", "main")

                id_parts = [doc_id]
                if clause_type and clause_type != "general":
                    id_parts.append(f"({clause_type})")
                if header:
                    id_parts.append(header)
                if page_start:
                    page_info = f"p.{page_start}" + (f"-{page_end}" if page_end and page_end != page_start else "")
                    id_parts.append(page_info)
                if search_type != "main":
                    id_parts.append(f"[{search_type}]")
                section_id = " :: ".join(id_parts)

                chunk_text = (chunk.get("text") or "").strip()
                formatted = f"[{section_id}]\n{chunk_text}\n"
                if total_chars + len(formatted) <= max_chars:
                    pieces.append(formatted)
                    total_chars += len(formatted)
                    sources.append({
                        "id": chunk["id"],
                        "doc_id": doc_id,
                        "header": header,
                        "clause_type": clause_type,
                        "page_start": page_start,
                        "page_end": page_end,
                        "score": round(chunk["score"], 4),
                        "search_type": search_type,
                        "query_used": chunk.get("query_used", ""),
                        "text_preview": chunk_text[:150] + "..." if len(chunk_text) > 150 else chunk_text,
                    })
                else:
                    break
        
        context = "\n---\n".join(pieces)
        return context, sources
    
    def retrieve_comprehensive(self, question: str, k: int = 12, 
                             where: Optional[Dict[str, Any]] = None,
                             use_mmr: bool = True, 
                             **kwargs) -> Tuple[List[Dict[str, Any]], str, List[Dict[str, Any]]]:
        """
        Comprehensive multi-strategy retrieval
        """
        # Generate query variations
        queries = self._expand_query(question)
        print(f"[enhanced_retriever] Generated {len(queries)} query variations")
        
        # Search across all collections
        result_sets: List[List[Dict[str, Any]]] = []
        
        if self.main_collection:
            main_results = self._search_collection(self.main_collection, queries, k=k*2, where=where)
            result_sets.append(main_results)
            print(f"[enhanced_retriever] Main collection: {len(main_results)} results")
        
        # Entity collection for party queries
        if self.entity_collection and any(w in question.lower() for w in INTENT_KEYWORDS["entity"]):
            entity_results = self._search_collection(self.entity_collection, queries, k=k, where=where)
            result_sets.append(entity_results)
            print(f"[enhanced_retriever] Entity collection: {len(entity_results)} results")
        
        if self.clause_collection:
            clause_results = self._search_collection(self.clause_collection, queries, k=k, where=where)
            result_sets.append(clause_results)
            print(f"[enhanced_retriever] Clause collection: {len(clause_results)} results")
        
        if not result_sets:
            return [], "", []
        
        # Merge & dedupe
        merged = self._merge_and_deduplicate(result_sets)
        print(f"[enhanced_retriever] Merged results: {len(merged)}")
        
        # Intent-aware rerank
        reranked = self._rerank_by_query_intent(merged, question)
        
        # MMR (safe)
        if use_mmr and len(reranked) > k:
            try:
                qvec = np.array(self._embed_texts([question])[0], dtype=np.float32)
                final_results = self._advanced_mmr(qvec, reranked, k, lambda_mult=0.7)
            except Exception as e:
                logging.warning(f"MMR fallback due to error: {e}")
                final_results = reranked[:k]
        else:
            final_results = reranked[:k]
        
        # Clean up embeddings from final results
        for r in final_results:
            r.pop("embedding", None)
        
        # Build context
        context, sources = self._build_enhanced_context(final_results)
        
        print(f"[enhanced_retriever] Final results: {len(final_results)}")
        return final_results, context, sources

    def retrieve_entities_focused(self, question: str, k: int = 8) -> Tuple[List[Dict[str, Any]], str, List[Dict[str, Any]]]:
        """
        Entity-focused retrieval for questions about companies, people, etc.
        """
        entity_queries = [
            question,
            f"companies and parties: {question}",
            f"entities mentioned: {question}",
            f"lessor and lessee: {question}",
        ]
        
        results: List[Dict[str, Any]] = []
        if self.entity_collection:
            results.extend(self._search_collection(self.entity_collection, entity_queries, k=k*2))
        if self.main_collection:
            results.extend(self._search_collection(self.main_collection, entity_queries, k=k))
        
        merged = self._merge_and_deduplicate([results])
        final_results = merged[:k]
        
        for r in final_results:
            r.pop("embedding", None)
        
        context, sources = self._build_enhanced_context(final_results)
        return final_results, context, sources


# Factory function for backward compatibility
def get_enhanced_retriever(collection_prefix: str = COLLECTION_NAME) -> EnhancedRetriever:
    return EnhancedRetriever(collection_prefix)


# Convenience functions
def retrieve_advanced(question: str, k: int = 8, **kwargs):
    """Enhanced retrieval with all improvements"""
    retriever = get_enhanced_retriever()
    return retriever.retrieve_comprehensive(question, k=k, **kwargs)


def retrieve_entities(question: str, k: int = 8):
    """Entity-focused retrieval"""
    retriever = get_enhanced_retriever()
    return retriever.retrieve_entities_focused(question, k=k)


# Backward compatibility
def retrieve(*args, **kwargs):
    return retrieve_advanced(*args, **kwargs)
