# app/api/rag.py - Generalized with Enhanced Retrieval and Gemini
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, validator

router = APIRouter(prefix="", tags=["rag"])

# Use the same default as llm_enhanced_retrieval
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")


class RetrieveRequest(BaseModel):
    question: str = Field(..., description="Natural language question about the document")
    k: int = Field(12, ge=1, le=50)
    candidate_pool: int = Field(40, ge=1, le=200)
    where: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Chroma metadata filter")
    use_mmr: bool = True
    retrieval_method: str = Field("comprehensive", description="comprehensive|hybrid|multi_hop")

    @validator("where", pre=True)
    def _ensure_dict(cls, v):
        if v is None or (isinstance(v, dict) and "additionalProp1" in v):
            return {}
        return v if isinstance(v, dict) else {}


class AskRequest(BaseModel):
    question: str = Field(..., description="User question about the document")
    k: int = Field(15, description="Number of chunks to retrieve")
    retrieval_method: str = Field("comprehensive", description="Retrieval strategy")
    max_new_tokens: int = Field(500, ge=1, le=1024)
    temperature: float = Field(0.1, ge=0.0, le=1.0)
    use_gemini: bool = Field(True, description="Use Gemini for response generation")


class RetrievedChunk(BaseModel):
    id: str
    text: str
    score: float
    metadata: Dict[str, Any]


class AskResponse(BaseModel):
    answer: str
    used_model: str
    chunks: List[RetrievedChunk]
    retrieval_method: str
    total_chunks_found: int
    analysis: Optional[Dict[str, Any]] = None


def comprehensive_retrieve_with_enterprise_system(
    question: str, k: int, method: str = "comprehensive"
) -> Dict[str, Any]:
    """Use the enterprise RAG system for comprehensive retrieval."""
    try:
        from app.services.llm_enhanced_retrieval import enterprise_retrieve

        result = enterprise_retrieve(question=question, k=k, method=method)
        return {
            "chunks": result.get("chunks", []),
            "context": result.get("context", ""),
            "sources": result.get("sources", []),
            "entities": result.get("entities_found", {}),
            "analysis": {
                "method_used": result.get("method_used", method),
                "confidence_score": result.get("confidence_score", 0.5),
                "total_chunks": result.get("total_chunks", 0),
            },
            "method_used": result.get("method_used", method),
        }

    except Exception as e:
        print(f"Enterprise retrieval failed: {e}")
        # Fallback to enhanced embeddings directly
        try:
            from app.services.enhanced_embeddings import EnhancedChromaService

            svc = EnhancedChromaService()
            # Basic similarity query against main collection
            results = svc.main_collection.query(
                query_texts=[question],
                n_results=k,
                include=["documents", "metadatas", "distances"],
            )

            chunks: List[Dict[str, Any]] = []
            if results and results.get("documents"):
                docs = results["documents"][0]
                metas = results.get("metadatas", [[]])[0] if results.get("metadatas") else [{}] * len(docs)
                dists = results.get("distances", [[]])[0] if results.get("distances") else [1.0] * len(docs)

                for i, (doc, metadata, distance) in enumerate(zip(docs, metas, dists)):
                    try:
                        score = float(1.0 - float(distance))
                    except Exception:
                        score = 0.0
                    chunks.append(
                        {
                            "id": f"chunk_{i}",
                            "text": doc or "",
                            "score": score,
                            "metadata": metadata or {},
                        }
                    )

            return {
                "chunks": chunks,
                "context": "",
                "sources": [],
                "entities": {},
                "analysis": {"fallback_used": True},
                "method_used": "enhanced_fallback",
            }

        except Exception as e2:
            print(f"Enhanced fallback also failed: {e2}")
            return {
                "chunks": [],
                "context": "",
                "sources": [],
                "entities": {},
                "analysis": {"error": f"All retrieval failed: {str(e)} | {str(e2)}"},
                "method_used": "complete_failure",
            }


def extract_entities_from_chunks(chunks: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Extract entities from retrieved chunks' metadata (aligned with ingest keys)."""
    # Align with your ingest: companies_extracted, people_extracted, amounts_extracted, dates_extracted, addresses/areas
    entities: Dict[str, set] = {
        "companies": set(),
        "people": set(),
        "amounts": set(),
        "dates": set(),
        "addresses": set(),
        "areas": set(),
    }

    for chunk in chunks:
        md = chunk.get("metadata", {}) or {}

        # Generic extracted lists (semicolon-separated)
        for key, target in [
            ("companies_extracted", "companies"),
            ("people_extracted", "people"),
            ("amounts_extracted", "amounts"),
            ("dates_extracted", "dates"),
            ("addresses_extracted", "addresses"),
            ("areas_extracted", "areas"),
        ]:
            val = md.get(key)
            if val:
                for item in str(val).split(";"):
                    item = item.strip()
                    if item:
                        entities[target].add(item)

        # Parties by role
        for role in ["lessor", "lessee", "buyer", "seller", "lender", "borrower", "manager", "owner", "contractor"]:
            val = md.get(role)
            if val:
                entities["companies"].add(str(val).strip())

    # Prune empties and convert to lists
    return {k: sorted(list(v)) for k, v in entities.items() if v}


def generate_gemini_answer(
    question: str, chunks: List[Dict[str, Any]], entities: Dict[str, List[str]], analysis: Dict[str, Any]
) -> str:
    """Generate answer using Gemini with comprehensive context."""
    try:
        import google.generativeai as genai

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found")

        genai.configure(api_key=api_key)
        model_name = GEMINI_MODEL
        model = genai.GenerativeModel(model_name)

        # Build comprehensive context from chunks
        context_parts: List[str] = []
        for i, chunk in enumerate(chunks):
            md = chunk.get("metadata", {}) or {}
            header = md.get("header", f"Section {i+1}")
            doc_type = md.get("doc_type", "")
            clause_type = md.get("clause_type", "")
            page = md.get("page_start")

            source_info: List[str] = [header]
            if doc_type:
                source_info.append(f"({doc_type})")
            if clause_type and clause_type != "general":
                source_info.append(f"[{clause_type}]")
            if page is not None:
                source_info.append(f"p.{page}")

            stamp = f"[{' :: '.join(source_info)}]"
            context_parts.append(f"{stamp}\n{chunk.get('text','')}")

        context_text = "\n\n---\n\n".join(context_parts)

        # Adaptive prompting by intent
        ql = (question or "").lower()
        if any(w in ql for w in ["how many", "count", "companies", "parties", "lessor", "lessee"]):
            system_prompt = """You are an expert CRE document analyst.

TASK: Identify/count entities (companies/parties).

INSTRUCTIONS:
- Provide the exact count requested.
- List all entities with roles (lessor, lessee, buyer, seller, etc.).
- Base the answer ONLY on the provided content.
- Be precise and structured."""
        elif any(w in ql for w in ["rent", "payment", "amount", "cost", "price", "financial", "deposit", "service charge"]):
            system_prompt = """You are an expert CRE document analyst.

TASK: Extract financial terms.

INSTRUCTIONS:
- Extract ALL monetary amounts and their purposes.
- Include schedules, due dates, escalation clauses.
- Specify the currency when explicit.
- Base the answer ONLY on the provided content."""
        elif any(w in ql for w in ["term", "duration", "date", "period", "when", "commencement", "effective", "expiry", "expiration"]):
            system_prompt = """You are an expert CRE document analyst.

TASK: Extract lease terms and key dates.

INSTRUCTIONS:
- Extract ALL relevant dates and their meaning.
- Include term length, start/end dates, notice windows, renewals.
- Base the answer ONLY on the provided content."""
        else:
            system_prompt = """You are an expert CRE document analyst.

TASK: Provide a comprehensive answer.

INSTRUCTIONS:
- Use ONLY the provided content.
- Be thorough, well-organized, and cite section headers inline where helpful.
- If information is missing, say so explicitly."""

        # Add entity summary if available
        entity_summary = ""
        if entities:
            lines = []
            for etype, items in entities.items():
                if items:
                    lines.append(f"{etype.upper()}: {', '.join(items[:10])}")
            if lines:
                entity_summary = f"\n\nKEY ENTITIES IDENTIFIED:\n" + "\n".join(lines)

        final_prompt = f"""{system_prompt}

QUESTION: {question}

DOCUMENT CONTENT:
{context_text}{entity_summary}

ANSWER:"""

        cfg = genai.GenerationConfig(
            temperature=0.1,
            max_output_tokens=min(int(analysis.get("max_new_tokens", 500)) if analysis else 500, 1024),
        )
        resp = model.generate_content(final_prompt, generation_config=cfg)
        return (getattr(resp, "text", "") or "").strip() or "No answer could be generated from the provided context."

    except Exception as e:
        print(f"Gemini answer generation failed: {e}")

        # Structured fallback without LLM
        if entities:
            lines = []
            for etype, items in entities.items():
                if items:
                    lines.append(f"{etype.title()}: {', '.join(items)}")

            prefix = ""
            if any(w in (question or "").lower() for w in ["how many", "count", "companies"]):
                count = len(entities.get("companies", []))
                prefix = f"Found {count} companies in the document.\n\n"

            return (prefix + "Based on the retrieved document sections, key entities:\n\n" + "\n".join(lines)
                    + f"\n\n(Analyzed {len(chunks)} sections)").strip()

        return f"Retrieved {len(chunks)} relevant sections but could not generate an answer. Please try rephrasing the question."


@router.post("/test-query", summary="Test Enhanced Retrieval System")
def test_query(payload: RetrieveRequest):
    """Test the enhanced retrieval system with comprehensive CRE document support."""
    try:
        result = comprehensive_retrieve_with_enterprise_system(
            question=payload.question, k=payload.k, method=payload.retrieval_method
        )

        chunks: List[Dict[str, Any]] = result.get("chunks", []) or []
        entities = extract_entities_from_chunks(chunks)
        analysis = result.get("analysis", {}) or {}
        method_used = result.get("method_used", payload.retrieval_method)

        # Small, safe preview
        preview: List[Dict[str, Any]] = []
        for chunk in chunks[:5]:
            score_val = chunk.get("score", 0.0)
            try:
                score_val = float(score_val)
            except Exception:
                score_val = 0.0

            md = chunk.get("metadata", {}) or {}
            preview.append(
                {
                    "id": chunk.get("id", ""),
                    "score": round(score_val, 3),
                    "text_preview": (chunk.get("text", "") or "")[:200] + "...",
                    "section": md.get("header", "Unknown"),
                    "doc_type": md.get("doc_type", "unknown"),
                    "clause_type": md.get("clause_type", "general"),
                }
            )

        return {
            "question": payload.question,
            "method_used": method_used,
            "total_chunks_found": len(chunks),
            "entities_extracted": entities,
            "document_analysis": analysis,
            "success": True,
            "chunks_preview": preview,
        }

    except Exception as e:
        return {
            "question": payload.question,
            "method_used": "error",
            "error": str(e),
            "success": False,
        }


@router.post("/ask", response_model=AskResponse, summary="Ask Questions with Enhanced CRE Analysis")
def ask(req: AskRequest) -> AskResponse:
    """Enhanced ask endpoint with enterprise retrieval and Gemini summarization."""
    # 1) Retrieve
    try:
        result = comprehensive_retrieve_with_enterprise_system(
            question=req.question, k=req.k, method=req.retrieval_method
        )
        chunks: List[Dict[str, Any]] = result.get("chunks", []) or []
        entities = extract_entities_from_chunks(chunks) if chunks else {}
        analysis = result.get("analysis", {}) or {}
        method = result.get("method_used", req.retrieval_method)
        # pass generation params down to LLM via analysis (used by generate_gemini_answer)
        analysis["max_new_tokens"] = req.max_new_tokens

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}")

    if not chunks:
        return AskResponse(
            answer=(
                "No relevant information found in the document to answer your question. "
                "The document may not contain the requested information, or the retrieval system encountered an issue."
            ),
            used_model="No model used",
            chunks=[],
            retrieval_method=method,
            total_chunks_found=0,
            analysis=analysis,
        )

    # 2) Answer
    try:
        if req.use_gemini:
            answer = generate_gemini_answer(req.question, chunks, entities, analysis)
            used_model = GEMINI_MODEL
        else:
            # Structured fallback without LLM
            answer_lines = [f"Found {len(chunks)} relevant sections in the document."]
            if entities:
                detail = []
                for etype, items in entities.items():
                    if items:
                        detail.append(f"{etype.title()}: {', '.join(items)}")
                if detail:
                    answer_lines.append("\nKey entities identified:\n" + "\n".join(detail))
            answer = "\n\n".join(answer_lines)
            used_model = "structured_fallback"

    except Exception as e:
        answer = f"Retrieved {len(chunks)} relevant sections but answer generation failed: {str(e)}"
        used_model = "error_fallback"

    # 3) Shape response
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

    return AskResponse(
        answer=answer,
        used_model=used_model,
        chunks=response_chunks,
        retrieval_method=method,
        total_chunks_found=len(response_chunks),
        analysis={
            "entities_found": entities,
            "document_analysis": analysis,
            "confidence": analysis.get("confidence_score", 0.7),
            "retrieval_stats": {
                "method_used": method,
                "chunks_analyzed": len(response_chunks),
                "entities_extracted": sum(len(v) for v in entities.values()) if entities else 0,
            },
        },
    )
