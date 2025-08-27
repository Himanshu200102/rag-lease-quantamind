# app/api/ask.py
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(tags=["rag"])

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")


class RetrievedChunk(BaseModel):
    id: str
    text: str
    score: float
    metadata: Dict[str, Any]


class AskRequest(BaseModel):
    question: str = Field(..., description="User question")
    k: int = Field(12, description="How many chunks to retrieve")
    candidate_pool: int = Field(40, description="Initial pool size (not used in enterprise system)")
    where: Optional[Dict[str, Any]] = Field(None, description="Metadata filter (optional)")
    use_mmr: bool = Field(True, description="Use MMR diversification (handled by enterprise system)")
    use_enhanced: bool = Field(True, description="Use enterprise retrieval system")
    retrieval_method: str = Field("comprehensive", description="comprehensive|hybrid|multi_hop")

    max_new_tokens: int = Field(500, ge=1, le=1024)
    temperature: float = Field(0.1, ge=0.0, le=1.0)
    use_gemini: bool = Field(True, description="Use Gemini for answer generation")


class AskResponse(BaseModel):
    answer: str
    used_model: str
    chunks: List[RetrievedChunk]
    retrieval_method: str
    total_chunks_found: int
    entities_found: Optional[Dict[str, List[str]]] = None
    analysis: Optional[Dict[str, Any]] = None


def get_enterprise_retrieval_result(
    question: str, k: int = 12, method: str = "comprehensive"
) -> Dict[str, Any]:
    """Get results from the enterprise retrieval system."""
    try:
        from app.services.llm_enhanced_retrieval import enterprise_retrieve

        result = enterprise_retrieve(question=question, k=k, method=method)
        return {
            "chunks": result.get("chunks", []),
            "entities": result.get("entities_found", {}),
            "method_used": result.get("method_used", method),
            "confidence": result.get("confidence_score", 0.7),
            "success": True,
        }

    except Exception as e:
        print(f"Enterprise retrieval failed: {e}")
        try:
            from app.services.enhanced_embeddings import EnhancedChromaService

            svc = EnhancedChromaService()

            main_results = svc.main_collection.query(
                query_texts=[question],
                n_results=max(1, k // 2),
                include=["documents", "metadatas", "distances"],
            )

            entity_results = svc.entity_collection.query(
                query_texts=[question],
                n_results=max(1, k // 4),
                include=["documents", "metadatas", "distances"],
            )

            chunks: List[Dict[str, Any]] = []
            entities: Dict[str, set] = {
                "companies": set(),
                "people": set(),
                "amounts": set(),
                "dates": set(),
                "addresses": set(),
                "areas": set(),
            }

            def _append_results(prefix: str, res: Dict[str, Any]):
                if not (res and res.get("documents")):
                    return
                docs = res["documents"][0]
                metas = res.get("metadatas", [[]])[0] if res.get("metadatas") else [{}] * len(docs)
                dists = res.get("distances", [[]])[0] if res.get("distances") else [1.0] * len(docs)

                for i, (doc, md, dist) in enumerate(zip(docs, metas, dists)):
                    try:
                        score = float(1.0 - float(dist))
                    except Exception:
                        score = 0.0
                    chunks.append(
                        {
                            "id": f"{prefix}_{i}",
                            "text": doc or "",
                            "score": score,
                            "metadata": md or {},
                        }
                    )

                    md = md or {}
                    for k_meta, bucket in [
                        ("companies_extracted", "companies"),
                        ("people_extracted", "people"),
                        ("amounts_extracted", "amounts"),
                        ("dates_extracted", "dates"),
                        ("addresses_extracted", "addresses"),
                        ("areas_extracted", "areas"),
                    ]:
                        val = md.get(k_meta)
                        if val:
                            for item in str(val).split(";"):
                                item = item.strip()
                                if item:
                                    entities[bucket].add(item)
                    for role in ["lessor", "lessee", "buyer", "seller", "lender", "borrower", "manager", "owner", "contractor"]:
                        if md.get(role):
                            entities["companies"].add(str(md[role]).strip())

            _append_results("main", main_results)
            _append_results("entity", entity_results)

            chunks.sort(key=lambda x: x.get("score", 0.0), reverse=True)
            chunks = chunks[:k]

            return {
                "chunks": chunks,
                "entities": {k: sorted(list(v)) for k, v in entities.items() if v},
                "method_used": "enhanced_fallback",
                "confidence": 0.6,
                "success": True,
            }

        except Exception as e2:
            return {
                "chunks": [],
                "entities": {},
                "method_used": "failed",
                "confidence": 0.0,
                "success": False,
                "error": f"All retrieval methods failed: {str(e)} | {str(e2)}",
            }


def generate_gemini_response(
    question: str,
    chunks: List[Dict[str, Any]],
    entities: Dict[str, List[str]],
    *,
    model_name: str = GEMINI_MODEL,
    temperature: float = 0.1,
    max_new_tokens: int = 500,
) -> str:
    """Generate comprehensive response using Gemini."""
    try:
        import google.generativeai as genai

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name)

        context_sections: List[str] = []
        for i, chunk in enumerate(chunks[:15]):  # keep prompt compact
            md = chunk.get("metadata", {}) or {}
            header = md.get("header", f"Section {i+1}")
            doc_type = md.get("doc_type", "")
            clause_type = md.get("clause_type", "")
            page = md.get("page_start")

            parts = [header]
            if doc_type:
                parts.append(f"({doc_type})")
            if clause_type and clause_type != "general":
                parts.append(f"[{clause_type}]")
            if page is not None:
                parts.append(f"p.{page}")

            stamp = f"[{' :: '.join(parts)}]"
            context_sections.append(f"{stamp}\n{chunk.get('text','')}")

        context_text = "\n\n---\n\n".join(context_sections)

        ql = (question or "").lower()
        if any(w in ql for w in ["how many", "count", "number of", "companies", "parties", "lessor", "lessee"]):
            sys_inst = """You are an expert at analyzing commercial real estate documents for entity identification and counting.

CRITICAL INSTRUCTIONS:
- Provide the exact count requested.
- List all entities with roles (lessor, lessee, buyer, seller, etc.).
- Base your answer ONLY on the provided content."""
        elif any(w in ql for w in ["rent", "payment", "amount", "cost", "price", "financial", "money", "deposit", "service charge"]):
            sys_inst = """You are an expert at analyzing financial terms in commercial real estate documents.

CRITICAL INSTRUCTIONS:
- Extract all monetary amounts with their purposes.
- Include payment schedules, escalation, and due dates.
- Specify currency when explicit.
- Base your answer ONLY on the provided content."""
        elif any(w in ql for w in ["term", "duration", "period", "date", "when", "timeline", "commencement", "effective", "expiry", "expiration"]):
            sys_inst = """You are an expert at analyzing dates, terms, and timelines in commercial real estate documents.

CRITICAL INSTRUCTIONS:
- Extract all relevant dates and their significance.
- Include term length, start/end dates, notices, renewals.
- Base your answer ONLY on the provided content."""
        else:
            sys_inst = """You are an expert commercial real estate document analyst.

CRITICAL INSTRUCTIONS:
- Provide a comprehensive but grounded answer.
- Use ONLY the provided content.
- If information is missing, state that explicitly."""

        entity_summary = ""
        if entities:
            lines = []
            for etype, values in entities.items():
                if values:
                    lines.append(f"{etype.upper()}: {', '.join(values[:10])}")
            if lines:
                entity_summary = "\n\nKEY ENTITIES IDENTIFIED:\n" + "\n".join(lines)

        final_prompt = f"""{sys_inst}

QUESTION: {question}

DOCUMENT CONTENT:
{context_text}{entity_summary}

ANSWER:"""

        cfg = genai.GenerationConfig(temperature=temperature, max_output_tokens=min(max_new_tokens, 1024))
        resp = model.generate_content(final_prompt, generation_config=cfg)
        text = (getattr(resp, "text", "") or "").strip()
        return text or "No answer could be generated from the provided context."

    except Exception as e:
        print(f"Gemini response generation failed: {e}")

        if entities:
            parts = []
            for etype, vals in entities.items():
                if vals:
                    parts.append(f"{etype.title()}: {', '.join(vals)}")

            prefix = ""
            if any(w in (question or "").lower() for w in ["how many", "companies", "parties"]):
                count = len(entities.get("companies", []))
                prefix = f"Found {count} companies in the document.\n\n"

            return (prefix + "Based on retrieved sections, key entities:\n\n" + "\n".join(parts)
                    + f"\n\n(Analyzed {len(chunks)} document sections)").strip()

        return f"Retrieved {len(chunks)} relevant document sections, but detailed analysis failed. Try rephrasing the question."


@router.post("/ask", response_model=AskResponse, summary="Ask Questions with Enterprise CRE Analysis")
def ask(req: AskRequest) -> AskResponse:
    """Enhanced ask endpoint with enterprise retrieval and Gemini analysis."""

    # 1) Retrieval
    retrieval_result = get_enterprise_retrieval_result(
        question=req.question, k=req.k, method=req.retrieval_method if req.use_enhanced else "basic"
    )

    if not retrieval_result.get("success"):
        raise HTTPException(status_code=500, detail=retrieval_result.get("error", "Retrieval failed"))

    chunks: List[Dict[str, Any]] = retrieval_result.get("chunks", []) or []
    entities: Dict[str, List[str]] = retrieval_result.get("entities", {}) or {}
    method_used = retrieval_result.get("method_used", req.retrieval_method)

    if not chunks:
        return AskResponse(
            answer=(
                "No relevant information found in the document to answer your question. "
                "The document may not contain the requested information."
            ),
            used_model="No model used",
            chunks=[],
            retrieval_method=method_used,
            total_chunks_found=0,
            entities_found=entities,
        )

    try:
        if req.use_gemini:
            answer = generate_gemini_response(
                req.question,
                chunks,
                entities,
                model_name=GEMINI_MODEL,
                temperature=req.temperature,
                max_new_tokens=req.max_new_tokens,
            )
            used_model = GEMINI_MODEL
        else:
            # Structured fallback (no LLM)
            lines = [f"Retrieved {len(chunks)} relevant sections from the document."]
            if entities:
                lines.append("Key information extracted:")
                for etype, items in entities.items():
                    if items:
                        lines.append(f"• {etype.title()}: {', '.join(items[:5])}" + (f"  (+{len(items)-5} more)" if len(items) > 5 else ""))
            if any(w in req.question.lower() for w in ["how many", "companies"]):
                company_count = len(entities.get("companies", []))
                lines.insert(0, f"Found {company_count} companies in the document.")
            answer = "\n".join(lines)
            used_model = "structured_analysis"
    except Exception as e:
        answer = f"Retrieved {len(chunks)} relevant sections but answer generation encountered an issue: {str(e)}"
        used_model = "error_fallback"

    response_chunks: List[RetrievedChunk] = []
    for i, c in enumerate(chunks):
        score_val = c.get("score", 0.0)
        try:
            score_val = float(score_val)
        except Exception:
            score_val = 0.0

        response_chunks.append(
            RetrievedChunk(
                id=c.get("id", f"chunk_{i}"),
                text=c.get("text", "") or "",
                score=score_val,
                metadata=c.get("metadata", {}) or {},
            )
        )

    try:
        num_entities = sum(len(v) for v in entities.values()) if entities else 0
    except Exception:
        num_entities = 0

    analysis = {
        "confidence_score": retrieval_result.get("confidence", 0.7),
        "retrieval_method": method_used,
        "chunks_analyzed": len(chunks),
        "entities_extracted": num_entities,
        "document_types": list(
            { (c.get("metadata", {}) or {}).get("doc_type", "unknown") for c in chunks }
        ),
        "clause_types": list(
            {
                (c.get("metadata", {}) or {}).get("clause_type", "general")
                for c in chunks
                if (c.get("metadata", {}) or {}).get("clause_type") not in (None, "", "general")
            }
        ),
    }

    return AskResponse(
        answer=answer,
        used_model=used_model,
        chunks=response_chunks,
        retrieval_method=method_used,
        total_chunks_found=len(response_chunks),
        entities_found=entities,
        analysis=analysis,
    )



@router.post("/ask-companies", summary="Ask about Companies/Parties")
def ask_companies(
    question: str = "How many companies are there in this contract? Who are the parties involved?",
):
    """Specialized endpoint optimized for company/party identification questions."""
    req = AskRequest(
        question=question,
        k=15,  
        use_enhanced=True,
        use_gemini=True,
        retrieval_method="comprehensive",
        temperature=0.05,  # Low temp for factuality
        max_new_tokens=400,
    )
    return ask(req)


@router.post("/ask-financial", summary="Ask about Financial Terms")
def ask_financial(question: str = "What are the rent amounts, payments, and financial terms?"):
    """Specialized endpoint optimized for financial questions."""
    req = AskRequest(
        question=question,
        k=12,
        use_enhanced=True,
        use_gemini=True,
        retrieval_method="comprehensive",
        temperature=0.1,
        max_new_tokens=500,
    )
    return ask(req)


@router.post("/ask-terms", summary="Ask about Lease Terms and Dates")
def ask_terms(question: str = "What are the lease term, duration, and key dates?"):
    """Specialized endpoint optimized for lease terms and temporal questions."""
    req = AskRequest(
        question=question,
        k=10,
        use_enhanced=True,
        use_gemini=True,
        retrieval_method="comprehensive",
        temperature=0.1,
        max_new_tokens=450,
    )
    return ask(req)


@router.post("/ask-comprehensive", summary="Comprehensive Document Analysis")
def ask_comprehensive(
    question: str = "Provide a comprehensive summary of this document including parties, financial terms, and key obligations.",
):
    """Specialized endpoint for comprehensive document analysis."""
    req = AskRequest(
        question=question,
        k=20,  # More chunks for comprehensive analysis
        use_enhanced=True,
        use_gemini=True,
        retrieval_method="comprehensive",
        temperature=0.15,
        max_new_tokens=800,
    )
    return ask(req)
