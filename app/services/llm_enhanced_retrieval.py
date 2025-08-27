# app/services/llm_enhanced_retrieval.py
from __future__ import annotations
import os
import json
import re
import time
import logging
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass

import numpy as np
import google.generativeai as genai

from app.services.enhanced_retriever import EnhancedRetriever

# ---------------- Configuration ----------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
_DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

# Domain aliasing (mirrors retriever’s logic for better synergy)
TERM_ALIASES: Dict[str, List[str]] = {
    "effective date": ["commencement date", "start date", "date of commencement"],
    "lease term": ["tenure", "term", "duration"],
    "end date": ["expiration date", "expiry date"],
    "rent": ["base rent", "monthly rent", "lease rent"],
    "security deposit": ["refundable deposit", "deposit", "security money"],
}

INTENT_CANON: Dict[str, List[str]] = {
    "entity_search": ["company", "companies", "party", "parties", "lessor", "lessee", "who"],
    "financial_terms": ["rent", "payment", "amount", "price", "cost", "deposit", "security", "service charge", "monthly"],
    "temporal_info": ["term", "tenure", "commencement", "effective", "expiration", "expiry", "end date", "start date", "when"],
    "legal_clauses": ["assignment", "sublease", "insurance", "taxes", "use", "improvements", "maintenance", "termination", "notice"],
    "comprehensive_summary": [],
}

# ---------------- Data classes ----------------
@dataclass
class QueryAnalysis:
    intent: str
    entities_needed: List[str]
    query_expansions: List[str]
    search_strategy: str
    expected_answer_type: str
    confidence: float

# ---------------- Helpers ----------------
def strip_markdown_json(response_text: str) -> str:
    """Strip markdown fences; leave plain text."""
    s = (response_text or "").strip()
    if s.startswith("```json"):
        s = s[len("```json"):].strip()
        if s.endswith("```"):
            s = s[:-3].strip()
    elif s.startswith("```"):
        s = s[3:].strip()
        if s.endswith("```"):
            s = s[:-3].strip()
    return s

# capture first JSON-like block if LLM adds commentary
_JSON_BLOCK_RE = re.compile(r"(\{[\s\S]*\}|\[[\s\S]*\])")

def _coerce_json(text: str) -> Any:
    """
    Best-effort JSON loader:
    - strips code fences
    - extracts first {...} or [...] block if extra prose exists
    - tries single-quote to double-quote swap if needed (minimal)
    """
    if not text:
        raise ValueError("empty text")
    s = strip_markdown_json(text)
    # try raw first
    try:
        return json.loads(s)
    except Exception:
        pass
    # extract first JSON-ish block
    m = _JSON_BLOCK_RE.search(s)
    if m:
        snippet = m.group(1).strip()
        try:
            return json.loads(snippet)
        except Exception:
            # minimal single-quote remediation
            snippet2 = re.sub(r"(?<!\\)'", '"', snippet)
            return json.loads(snippet2)
    # last resort: replace single quotes globally (bounded risk)
    s2 = re.sub(r"(?<!\\)'", '"', s)
    return json.loads(s2)

def _infer_intent_heuristic(q: str) -> str:
    ql = (q or "").lower()
    for intent, kws in INTENT_CANON.items():
        if any(k in ql for k in kws):
            return intent
    return "comprehensive_summary"

def _strip_variant_suffix(cid: str) -> str:
    base = cid.replace("_entities", "").replace("_clause", "")
    base = re.sub(r"_w\d+$", "", base)  # if you add windowed suffixes later
    return base

def _merge_unique_by_base_id(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: Set[str] = set()
    out: List[Dict[str, Any]] = []
    for ch in sorted(chunks, key=lambda x: float(x.get("score", 0.0)), reverse=True):
        key = _strip_variant_suffix(str(ch.get("id", "")))
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(ch)
    return out

# ---------------- LLM wrapper ----------------
class _Gemini:
    def __init__(self, model_name: str = _DEFAULT_MODEL):
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY not found in environment")
        genai.configure(api_key=GEMINI_API_KEY)
        self.model_name = model_name
        self.model = genai.GenerativeModel(model_name)

    def gen(self, prompt: str, temp: float = 0.2, max_tokens: int = 1024, retries: int = 1) -> str:
        cfg = genai.GenerationConfig(temperature=temp, max_output_tokens=max_tokens)
        err: Optional[Exception] = None
        for attempt in range(retries + 1):
            try:
                resp = self.model.generate_content(prompt, generation_config=cfg)
                return (getattr(resp, "text", "") or "").strip()
            except Exception as e:
                err = e
                time.sleep(0.4 * (attempt + 1))
                # optional fallback to a sturdier model after first failure
                if attempt == 0 and self.model_name != "gemini-1.5-pro":
                    try:
                        self.model = genai.GenerativeModel("gemini-1.5-pro")
                    except Exception:
                        pass
        raise err if err else RuntimeError("LLM generation failed")

# ---------------- Core class ----------------
class LLMEnhancedRetriever:
    """
    Enterprise-level retrieval using LLM for:
    1) Query analysis & expansion  2) LLM reranking
    3) Gap detection               4) Multi-hop retrieval
    """
    def __init__(self, collection_prefix: str = "lease_chunks"):
        self.llm = _Gemini(_DEFAULT_MODEL)
        self.base_retriever = EnhancedRetriever(collection_prefix)

    # -------- Query analysis --------
    def analyze_query_with_llm(self, question: str) -> QueryAnalysis:
        """Use Gemini to deeply analyze the user's query; fallback to heuristics."""
        analysis_prompt = f"""You are an expert at analyzing search queries for CRE/lease retrieval.

Analyze this query: "{question}"

Return ONLY valid JSON:
{{
  "intent": "entity_search|financial_terms|temporal_info|legal_clauses|comprehensive_summary",
  "entities_needed": ["companies","people","amounts","dates"],
  "query_expansions": ["5-9 semantically related queries"],
  "search_strategy": "broad|specific|multi_hop|entity_focused",
  "expected_answer_type": "count|list|explanation|summary|comparison",
  "confidence": 0.0-1.0
}}"""

        try:
            raw = self.llm.gen(analysis_prompt, temp=0.15, max_tokens=400)
            data = _coerce_json(raw)
            return QueryAnalysis(
                intent=str(data.get("intent") or _infer_intent_heuristic(question)),
                entities_needed=list(data.get("entities_needed") or []),
                query_expansions=list(data.get("query_expansions") or [question]),
                search_strategy=str(data.get("search_strategy") or "broad"),
                expected_answer_type=str(data.get("expected_answer_type") or "explanation"),
                confidence=float(data.get("confidence") or 0.5),
            )
        except Exception as e:
            logging.warning(f"LLM query analysis failed: {e}")
            return QueryAnalysis(
                intent=_infer_intent_heuristic(question),
                entities_needed=["companies", "people", "amounts", "dates"],
                query_expansions=[question],
                search_strategy="broad",
                expected_answer_type="explanation",
                confidence=0.35,
            )

    def _add_domain_alias_expansions(self, original_query: str, expansions: List[str]) -> List[str]:
        ql = (original_query or "").lower()
        out = list(expansions or [])
        # apply domain aliases both ways
        for canonical, alts in TERM_ALIASES.items():
            if canonical in ql:
                for a in alts:
                    out.append(ql.replace(canonical, a))
                    out.append(f"{ql} {a}")
            else:
                for a in alts:
                    if a in ql:
                        out.append(ql.replace(a, canonical))
                        out.append(f"{ql} {canonical}")
        # dedupe preserving order
        seen = set()
        final: List[str] = []
        for q in [original_query, *out]:
            if q not in seen:
                seen.add(q)
                final.append(q)
        return final

    def generate_search_queries(self, original_query: str, analysis: QueryAnalysis) -> List[str]:
        """Generate comprehensive search queries using LLM + domain alias expansion."""
        prompt = f"""Generate 8-12 search queries for a lease/CRE retrieval system.

Original query: "{original_query}"
Intent: {analysis.intent}
Entities needed: {analysis.entities_needed}
Expected answer: {analysis.expected_answer_type}

Constraints:
- Lease/legal language phrasings
- Include direct, paraphrased, entity-focused, and context queries
- Output ONLY a JSON array of strings
"""
        try:
            raw = self.llm.gen(prompt, temp=0.2, max_tokens=500)
            queries = _coerce_json(raw)
            if not isinstance(queries, list):
                queries = [original_query]
        except Exception as e:
            logging.warning(f"LLM query generation failed: {e}")
            queries = list(analysis.query_expansions or [original_query])

        return self._add_domain_alias_expansions(original_query, queries)

    # -------- Reranking --------
    def rerank_with_llm(self, chunks: List[Dict[str, Any]], original_query: str, analysis: QueryAnalysis) -> List[Dict[str, Any]]:
        """LLM ranking + metadata-aware hybrid boost."""
        if len(chunks) <= 3:
            return chunks

        summaries: List[Dict[str, Any]] = []
        for i, ch in enumerate(chunks[:15]):  # limit tokens
            md = ch.get("metadata", {}) or {}
            header = md.get("header", "")
            clause_type = md.get("clause_type", "")
            text_preview = (ch.get("text", "") or "")[:360]
            summaries.append({
                "index": i,
                "header": header,
                "clause_type": clause_type,
                "text_preview": text_preview,
                "score": round(float(ch.get("score", 0.0)), 4),
            })

        rerank_prompt = f"""Rerank these results for the query: "{original_query}"

Intent: {analysis.intent} | Expected: {analysis.expected_answer_type}

Chunks (JSON):
{json.dumps(summaries, indent=2)}

Return ONLY a JSON array of indices in best→worst order, e.g. [0,2,1]. Prefer:
- Direct answers to the query
- Complete clauses if needed
- For entity questions, chunks with multiple entities/roles
"""
        order: Optional[List[int]] = None
        try:
            raw = self.llm.gen(rerank_prompt, temp=0.0, max_tokens=300)
            data = _coerce_json(raw)
            if isinstance(data, list) and all(isinstance(x, int) for x in data):
                order = [x for x in data if 0 <= x < len(chunks)]
        except Exception as e:
            logging.warning(f"LLM rerank failed: {e}")

        if order:
            reordered = [chunks[i] for i in order]
            mentioned = set(order)
            reordered.extend([c for i, c in enumerate(chunks) if i not in mentioned])
        else:
            reordered = chunks

        # metadata-based hybrid boost (small, stable)
        ql = (original_query or "").lower()
        for r in reordered:
            md = r.get("metadata", {}) or {}
            boost = 0.0
            # header priority from ingest (if you set it)
            if md.get("header_priority") == 1:
                boost += 0.05
            # clause alignment
            ct = (md.get("clause_type") or "").lower()
            if any(k in ql for k in ["rent", "payment", "deposit", "service charge"]):
                if ct in ("rent", "financial", "security"):
                    boost += 0.05
                if md.get("amounts_extracted"):
                    boost += 0.05
            if any(k in ql for k in ["term", "tenure", "commencement", "effective", "expiration", "expiry"]):
                if ct == "term":
                    boost += 0.05
                if md.get("dates_extracted"):
                    boost += 0.05
            if any(k in ql for k in ["company", "companies", "party", "parties", "lessor", "lessee", "who"]):
                if any(md.get(k) for k in ["companies_extracted", "lessor", "lessee", "people_extracted"]):
                    boost += 0.06
                if md.get("search_type") == "entities":
                    boost += 0.04
            r["score"] = min(1.0, float(r.get("score", 0.0)) + boost)

        reordered.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
        return reordered

    # -------- Gap detection --------
    def detect_missing_information(self, question: str, chunks: List[Dict[str, Any]]) -> List[str]:
        """LLM + heuristics to propose follow-up searches."""
        ql = (question or "").lower()
        md_list = [c.get("metadata", {}) or {} for c in chunks[:8]]
        out: List[str] = []

        if any(k in ql for k in ["term", "tenure", "commencement", "effective", "expiration", "expiry"]):
            has_dates = any(m.get("dates_extracted") for m in md_list)
            if not has_dates:
                out += ["lease commencement and expiration date section", "renewal/extension and notice period clauses"]
        if any(k in ql for k in ["rent", "payment", "amount", "deposit", "service charge"]):
            has_amounts = any(m.get("amounts_extracted") for m in md_list)
            if not has_amounts:
                out += ["base rent and escalation schedule", "security deposit and refund terms"]

        # Ask LLM too; merge suggestions
        chunk_content = "\n\n".join([
            f"[{(c.get('metadata', {}) or {}).get('header','Section')}] {(c.get('text','') or '')[:220]}..."
            for c in chunks[:8]
        ])
        gap_prompt = f"""Original question: "{question}"

Retrieved content:
{chunk_content}

If anything is missing to fully answer, return ONLY a JSON array of follow-up search queries (0-6 items).
If complete, return [].
"""
        try:
            raw = self.llm.gen(gap_prompt, temp=0.1, max_tokens=300)
            data = _coerce_json(raw)
            if isinstance(data, list):
                out.extend([q for q in data if isinstance(q, str)])
        except Exception as e:
            logging.warning(f"Gap detection failed: {e}")

        # dedupe, preserve order
        seen = set()
        final: List[str] = []
        for q in out:
            if q not in seen:
                seen.add(q)
                final.append(q)
        return final

    # -------- Pipelines --------
    def enterprise_retrieve(self, question: str, k: int = 15, max_iterations: int = 2) -> Tuple[List[Dict[str, Any]], str, List[Dict[str, Any]]]:
        """
        Multi-stage:
        1) Analyze 2) Expand queries 3) Search 4) LLM rerank 5) Gap follow-ups
        """
        print(f"[Enterprise Retrieval] Starting for: {question}")

        analysis = self.analyze_query_with_llm(question)
        print(f"[Enterprise Retrieval] Intent: {analysis.intent}, Strategy: {analysis.search_strategy}")

        search_queries = self.generate_search_queries(question, analysis)
        print(f"[Enterprise Retrieval] Generated {len(search_queries)} search queries")

        all_chunks: List[Dict[str, Any]] = []

        # entity-leaning first pass when applicable
        if analysis.intent in ["entity_search"] or any(word in (question or "").lower() for word in ["compan", "part", "who"]):
            entity_chunks, _, _ = self.base_retriever.retrieve_entities_focused(question, k=max(4, k // 2))
            all_chunks.extend(entity_chunks)
            print(f"[Enterprise Retrieval] Entity search: {len(entity_chunks)} chunks")

        # comprehensive pass across expansions (cap to avoid explosion)
        for q in search_queries[:6]:
            try:
                q_chunks, _, _ = self.base_retriever.retrieve_comprehensive(q, k=max(6, k // 3))
                all_chunks.extend(q_chunks)
            except Exception as e:
                logging.warning(f"Search failed for query '{q}': {e}")

        # dedupe by base id
        unique_chunks = _merge_unique_by_base_id(all_chunks)
        unique_chunks.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
        top_chunks = unique_chunks[: max(k * 2, k)]
        print(f"[Enterprise Retrieval] Found {len(unique_chunks)} unique chunks")

        # LLM rerank + metadata boosts
        reranked = self.rerank_with_llm(top_chunks, question, analysis)
        reranked = _merge_unique_by_base_id(reranked)  # ensure dedupe after LLM reorder
        final_chunks = reranked[:k]

        # Gap detection & quick follow-ups (only when broad/multi-hop)
        if analysis.search_strategy in ["multi_hop", "broad"] and final_chunks:
            missing = self.detect_missing_information(question, final_chunks)
            if missing:
                print(f"[Enterprise Retrieval] Found {len(missing)} gaps, running follow-ups...")
                seen_ids = {c.get("id") for c in final_chunks}
                for gq in missing[:3]:
                    try:
                        g_chunks, _, _ = self.base_retriever.retrieve_comprehensive(gq, k=max(4, k // 4))
                        for gc in g_chunks:
                            if gc.get("id") not in seen_ids:
                                final_chunks.append(gc)
                                seen_ids.add(gc.get("id"))
                    except Exception as e:
                        logging.warning(f"Gap search failed for '{gq}': {e}")

                final_chunks = _merge_unique_by_base_id(final_chunks)[:k]

        # Build rich context
        context, sources = self.base_retriever._build_enhanced_context(final_chunks, max_chars=20000)
        print(f"[Enterprise Retrieval] Final result: {len(final_chunks)} chunks")
        return final_chunks, context, sources

    def hybrid_search(self, question: str, k: int = 12) -> Tuple[List[Dict[str, Any]], str, List[Dict[str, Any]]]:
        """
        Hybrid search: semantic candidates → LLM scoring → combine
        """
        candidates, _, _ = self.base_retriever.retrieve_comprehensive(question, k=k * 3)
        if not candidates:
            return [], "", []

        scored = self.score_chunks_with_llm(question, candidates)

        for ch in scored:
            sem = float(ch.get("score", 0.0))
            llm_s = float(ch.get("llm_relevance_score", 0.5))
            ch["combined_score"] = 0.6 * sem + 0.4 * llm_s

        scored.sort(key=lambda x: float(x.get("combined_score", 0.0)), reverse=True)
        final = scored[:k]
        # clean for response
        for r in final:
            r.pop("embedding", None)
        context, sources = self.base_retriever._build_enhanced_context(final)
        return final, context, sources

    def score_chunks_with_llm(self, question: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Score chunk relevance using LLM understanding (batched)."""
        batch_size = 5
        out: List[Dict[str, Any]] = []

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            chunk_texts = []
            for j, ch in enumerate(batch):
                md = ch.get("metadata", {}) or {}
                header = md.get("header", "")
                preview = (ch.get("text", "") or "")[:400]
                chunk_texts.append(f"Chunk {j}: [{header}]\n{preview}")

            scoring_prompt = f"""Question: "{question}"

Rate each chunk's relevance to the question on 0.0-1.0. Return ONLY JSON like:
{{"0": 0.8, "1": 0.3, "...": 0.9}}

Chunks:
{chr(10).join(chunk_texts)}
"""
            scores: Dict[str, float] = {}
            try:
                raw = self.llm.gen(scoring_prompt, temp=0.0, max_tokens=300)
                data = _coerce_json(raw)
                if isinstance(data, dict):
                    scores = {k: float(v) for k, v in data.items() if re.match(r"^\d+$", k)}
            except Exception as e:
                logging.warning(f"LLM scoring failed for batch {i}: {e}")
                scores = {}

            for j, ch in enumerate(batch):
                ch["llm_relevance_score"] = float(scores.get(str(j), 0.5))
                out.append(ch)

        return out

    def multi_hop_retrieval(self, question: str, k: int = 12, max_hops: int = 3) -> Tuple[List[Dict[str, Any]], str, List[Dict[str, Any]]]:
        """
        Multi-hop retrieval following information trails
        """
        all_chunks: List[Dict[str, Any]] = []
        processed: Set[str] = set()
        current: List[str] = [question]

        for hop in range(max_hops):
            print(f"[Multi-hop] Hop {hop + 1}: {len(current)} queries")
            hop_chunks: List[Dict[str, Any]] = []

            for q in current:
                if q in processed:
                    continue
                processed.add(q)
                chs, _, _ = self.base_retriever.retrieve_comprehensive(q, k=max(4, k // 2))
                hop_chunks.extend(chs)

            if not hop_chunks:
                break

            all_chunks.extend(hop_chunks)

            # next hop queries from content
            if hop < max_hops - 1:
                current = self.generate_followup_queries(hop_chunks, question)

        unique = _merge_unique_by_base_id(all_chunks)
        unique.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
        final = unique[:k]
        ctx, src = self.base_retriever._build_enhanced_context(final)
        return final, ctx, src

    def generate_followup_queries(self, chunks: List[Dict[str, Any]], original_question: str) -> List[str]:
        """Generate follow-up queries based on retrieved information."""
        chunk_content = "\n".join([
            f"{(c.get('metadata', {}) or {}).get('header', '')}: {(c.get('text','') or '')[:220]}"
            for c in chunks[:5]
        ])
        prompt = f"""Original question: "{original_question}"

Retrieved content:
{chunk_content}

Return ONLY a JSON array of 3-5 follow-up queries that extend coverage (related clauses, roles, amounts, dates).
"""
        try:
            raw = self.llm.gen(prompt, temp=0.2, max_tokens=300)
            data = _coerce_json(raw)
            if isinstance(data, list):
                return [s for s in data if isinstance(s, str)]
        except Exception as e:
            logging.warning(f"Follow-up generation failed: {e}")
        return []

# ---------------- System wrapper ----------------
class EnterpriseRAGSystem:
    """
    Complete enterprise RAG system combining all techniques
    """
    def __init__(self, collection_prefix: str = "lease_chunks"):
        self.llm_retriever = LLMEnhancedRetriever(collection_prefix)
    
    def enterprise_search(self, question: str, k: int = 12, method: str = "comprehensive") -> Dict[str, Any]:
        """
        Methods:
        - 'comprehensive' : Multi-stage search with LLM analysis
        - 'hybrid'        : Semantic + LLM scoring
        - 'multi_hop'     : Follow information trails
        """
        if method == "hybrid":
            chunks, context, sources = self.llm_retriever.hybrid_search(question, k)
            method_used = "hybrid"
        elif method == "multi_hop":
            chunks, context, sources = self.llm_retriever.multi_hop_retrieval(question, k)
            method_used = "multi_hop"
        else:
            chunks, context, sources = self.llm_retriever.enterprise_retrieve(question, k)
            method_used = "comprehensive"
        
        entities = self.extract_all_entities(chunks)
        confidence = self.calculate_confidence(question, chunks, entities)
        return {
            "chunks": chunks,
            "context": context,
            "sources": sources,
            "entities_found": entities,
            "confidence_score": confidence,
            "method_used": method_used,
            "total_chunks": len(chunks),
            "context_length": len(context),
        }
    
    def extract_all_entities(self, chunks: List[Dict[str, Any]]) -> Dict[str, List[str]]:
        """Extract entities from metadata fields (semicolon-separated)."""
        entities: Dict[str, Set[str]] = {
            "companies": set(),
            "people": set(),
            "amounts": set(),
            "dates": set(),
            "locations": set(),
        }
        for ch in chunks:
            md = ch.get("metadata", {}) or {}
            # Companies
            if md.get("companies_extracted"):
                companies = [c.strip() for c in str(md["companies_extracted"]).split(";") if c.strip()]
                entities["companies"].update(companies)
            for key in ["lessor", "lessee"]:
                if md.get(key):
                    entities["companies"].add(str(md[key]))
            # Others
            for et in ["people", "amounts", "dates", "locations"]:
                k = f"{et}_extracted"
                if md.get(k):
                    items = [x.strip() for x in str(md[k]).split(";") if x.strip()]
                    entities[et].update(items)

        return {k: sorted(list(v)) for k, v in entities.items() if v}
    
    def calculate_confidence(self, question: str, chunks: List[Dict[str, Any]], entities: Dict[str, List[str]]) -> float:
        """Simple confidence heuristic."""
        conf = 0.0
        conf += min(len(chunks) / 10.0, 0.3)
        if chunks:
            avg = sum(float(c.get("score", 0.0)) for c in chunks) / len(chunks)
            conf += max(0.0, min(avg, 1.0)) * 0.4
        ql = (question or "").lower()
        if "compan" in ql and entities.get("companies"):
            conf += 0.2
        if "amount" in ql and entities.get("amounts"):
            conf += 0.2
        return min(conf, 1.0)

# ---------------- Factories ----------------
def get_enterprise_rag_system(collection_prefix: str = "lease_chunks") -> EnterpriseRAGSystem:
    return EnterpriseRAGSystem(collection_prefix)

def enterprise_retrieve(question: str, k: int = 12, method: str = "comprehensive") -> Dict[str, Any]:
    """Main interface for enterprise retrieval"""
    system = get_enterprise_rag_system()
    return system.enterprise_search(question, k=k, method=method)
