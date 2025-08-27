from fastapi import FastAPI
from app.api import api_router
from dotenv import load_dotenv
load_dotenv() 
app = FastAPI(title="Lease RAG API", version="1.0.0")

@app.get("/")
def root():
    return {"ok": True, "service": "Lease RAG API"}

app.include_router(api_router)
