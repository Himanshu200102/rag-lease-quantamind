# app/api/ingest.py
from __future__ import annotations

import os
import json
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.embeddings import (
    ChromaService,
    DEFAULT_DB_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_EMBED_MODEL,
)

router = APIRouter(tags=["ingest"])


# ---------- Models ----------
class IngestRequest(BaseModel):
    chunks_dir: str = Field(..., description="Directory with *.jsonl chunk files")
    collection: str = Field(DEFAULT_COLLECTION, description="Chroma collection name")
    embedding_model: str = Field(
        DEFAULT_EMBED_MODEL, description="Sentence-Transformers model name"
    )
    batch_size: int = Field(128, description="Upsert batch size")
    db_dir: str = Field(DEFAULT_DB_DIR, description="Chroma persistence directory")


class EnhancedIngestRequest(BaseModel):
    chunks_dir: str = Field(..., description="Directory with *.jsonl chunk files")
    collection: Optional[str] = Field(
        None, description="Base collection name (will create _main, _entities, _clauses)"
    )
    embedding_model: Optional[str] = Field(
        None, description="Sentence-Transformers model name"
    )
    batch_size: int = Field(64, description="Upsert batch size for enhanced ingestion")
    db_dir: Optional[str] = Field(None, description="Chroma persistence directory")


# ---------- Helpers ----------
def _expand_path(p: Optional[str]) -> Optional[str]:
    if p is None:
        return None
    # Expand environment variables and ~
    return os.path.abspath(os.path.expanduser(os.path.expandvars(p)))


# ---------- Endpoints ----------
@router.post("/ingest", response_model=str, summary="Basic Ingest Chunks")
def ingest(req: IngestRequest):
    """
    Read JSONL chunk files from `chunks_dir`, embed with the requested model,
    and upsert into the specified Chroma collection.

    This is the basic ingestion method - use /ingest-enhanced for better CRE document support.
    """
    try:
        db_dir = _expand_path(req.db_dir) or DEFAULT_DB_DIR
        chunks_dir = _expand_path(req.chunks_dir) or req.chunks_dir

        svc = ChromaService(
            db_dir=db_dir,
            collection=req.collection,
            embedding_model=req.embedding_model,
        )
        msg = svc.ingest_dir(chunks_dir=chunks_dir, batch_size=req.batch_size)
        return msg
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Basic ingest failed: {e}")


@router.post("/ingest-enhanced", response_model=str, summary="Enhanced CRE Document Ingest")
def ingest_enhanced(req: EnhancedIngestRequest):
    """
    Enhanced ingestion with universal CRE document support:
    - Automatic document type detection
    - Entity extraction for all CRE document types
    - Multiple specialized collections (main, entities, clauses)
    - Rich contextual embeddings

    Recommended for all CRE document processing.
    """
    try:
        from app.services.enhanced_embeddings import EnhancedChromaService

        # Resolve values (with path expansion)
        db_dir = _expand_path(req.db_dir) or DEFAULT_DB_DIR
        collection = req.collection or DEFAULT_COLLECTION
        embedding_model = req.embedding_model or DEFAULT_EMBED_MODEL
        chunks_dir = _expand_path(req.chunks_dir) or req.chunks_dir

        svc = EnhancedChromaService(
            db_dir=db_dir,
            collection=collection,
            embedding_model=embedding_model,
        )

        msg = svc.ingest_dir(chunks_dir=chunks_dir, batch_size=req.batch_size)

        # Try to append stats in a pretty form
        try:
            stats = svc.get_document_stats()
            pretty = json.dumps(stats, indent=2, ensure_ascii=False)
            return f"{msg}\n\nDocument Statistics:\n{pretty}"
        except Exception:
            return msg

    except ImportError as e:
        raise HTTPException(
            status_code=500,
            detail=(
                "Enhanced embeddings service not available. "
                "Install required dependencies or use /ingest endpoint. "
                f"Error: {e}"
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Enhanced ingest failed: {e}")


@router.get("/collection-stats", summary="Get Collection Statistics")
def get_collection_stats():
    """
    Get detailed statistics about all collections including document types and counts.
    """
    try:
        from app.services.enhanced_embeddings import EnhancedChromaService

        svc = EnhancedChromaService()
        stats = svc.get_document_stats()

        return {
            "status": "success",
            "statistics": stats,
            "timestamp": "current",
        }

    except ImportError:
        raise HTTPException(
            status_code=500, detail="Enhanced embeddings service not available"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Stats collection failed: {e}")


@router.get("/test-collections", summary="Test Collection Status")
def test_collections():
    """
    Test the status of all collections (basic, main, entities, clauses)
    """
    try:
        import chromadb
        from chromadb.config import Settings

        client = chromadb.PersistentClient(
            path=DEFAULT_DB_DIR,
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )

        collections = client.list_collections()
        collection_info = {}

        for collection in collections:
            try:
                count = collection.count()
                collection_info[collection.name] = {
                    "exists": True,
                    "count": count,
                    "metadata": collection.metadata,
                }
            except Exception as e:
                collection_info[collection.name] = {
                    "exists": True,
                    "count": "error",
                    "error": str(e),
                }

        # Check for expected collections
        base_collection = DEFAULT_COLLECTION
        expected_basic = [base_collection]
        expected_enhanced = [
            f"{base_collection}_main",
            f"{base_collection}_entities",
            f"{base_collection}_clauses",
        ]

        basic_ready = base_collection in collection_info
        enhanced_ready = all(
            f"{base_collection}_{suffix}" in collection_info
            for suffix in ["main", "entities", "clauses"]
        )

        return {
            "collections_found": collection_info,
            "expected_basic": expected_basic,
            "expected_enhanced": expected_enhanced,
            "basic_ready": basic_ready,
            "enhanced_ready": enhanced_ready,
            "total_collections": len(collection_info),
            "recommendation": (
                "Use /ingest-enhanced for better CRE document support"
                if not enhanced_ready
                else "Enhanced collections ready"
            ),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Collection test failed: {e}")


@router.delete("/reset-collections", summary="Reset All Collections")
def reset_collections():
    """
    WARNING: This will delete all collections and their data.
    Use with caution - this action cannot be undone.
    """
    try:
        import chromadb
        from chromadb.config import Settings

        client = chromadb.PersistentClient(
            path=DEFAULT_DB_DIR,
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )

        # Get all collections before deletion
        collections = client.list_collections()
        collection_names = [c.name for c in collections]

        # Delete each collection
        for c in collections:
            client.delete_collection(c.name)

        return {
            "status": "success",
            "message": f"Deleted {len(collection_names)} collections",
            "deleted_collections": collection_names,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Collection reset failed: {e}")


@router.get("/health", summary="Check Ingestion Service Health")
def health_check():
    """
    Check if the ingestion service and its dependencies are working properly.
    NOTE: This will attempt to instantiate the embedding model.
    """
    try:
        health_status = {"status": "healthy", "services": {}}

        # Test basic ChromaDB connectivity
        try:
            import chromadb
            from chromadb.config import Settings

            client = chromadb.PersistentClient(
                path=DEFAULT_DB_DIR,
                settings=Settings(anonymized_telemetry=False, allow_reset=True),
            )
            collections = client.list_collections()
            health_status["services"]["chromadb"] = {
                "status": "healthy",
                "collections_count": len(collections),
            }
        except Exception as e:
            health_status["services"]["chromadb"] = {"status": "error", "error": str(e)}
            health_status["status"] = "degraded"

        # Test enhanced embeddings availability
        try:
            from app.services.enhanced_embeddings import EnhancedChromaService  # noqa: F401

            health_status["services"]["enhanced_embeddings"] = {"status": "available"}
        except ImportError as e:
            health_status["services"]["enhanced_embeddings"] = {
                "status": "unavailable",
                "error": str(e),
            }

        # Test embedding model
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(DEFAULT_EMBED_MODEL)
            test_embedding = model.encode(["test"], normalize_embeddings=True)
            dim = len(test_embedding[0]) if test_embedding is not None else None
            health_status["services"]["embedding_model"] = {
                "status": "healthy" if dim else "unknown",
                "model": DEFAULT_EMBED_MODEL,
                "dimension": dim,
            }
        except Exception as e:
            health_status["services"]["embedding_model"] = {
                "status": "error",
                "error": str(e),
            }
            health_status["status"] = "degraded"

        return health_status

    except Exception as e:
        return {"status": "error", "error": str(e)}
