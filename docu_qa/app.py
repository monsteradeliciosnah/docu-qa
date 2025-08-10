from __future__ import annotations
import os, json, pathlib, tempfile
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import numpy as np

import faiss  # type: ignore
from pdfminer.high_level import extract_text
from sentence_transformers import SentenceTransformer
ST = SentenceTransformer("all-MiniLM-L6-v2")

app = FastAPI(title="Docu-QA")
STORE = pathlib.Path("rag_store")
STORE.mkdir(parents=True, exist_ok=True)

def chunk(text: str, sz: int = 600, overlap: int = 100):
    words = text.split()
    i=0; chunks=[]
    while i < len(words):
        chunk = " ".join(words[i:i+sz]); chunks.append(chunk)
        i += max(1, sz - overlap)
    return chunks

def embed(texts):
    return ST.encode(texts, convert_to_numpy=True)

@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    raw = await file.read()
    name = file.filename or "upload"
    if name.lower().endswith(".pdf"):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(raw); tmp.flush()
            text = extract_text(tmp.name) or ""
    else:
        text = raw.decode("utf-8", errors="ignore")
    chunks = chunk(text)
    vecs = embed(chunks).astype("float32")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(STORE / "index.faiss"))
    (STORE / "chunks.json").write_text(json.dumps(chunks))
    return {"chunks": len(chunks)}

class Ask(BaseModel):
    q: str
    k: int = 5

@app.post("/ask")
async def ask(req: Ask):
    chunks = json.loads((STORE / "chunks.json").read_text())
    index = faiss.read_index(str(STORE / "index.faiss"))
    qv = embed([req.q]).astype("float32")
    D, I = index.search(qv, req.k)
    hits = [{"text": chunks[int(i)], "score": float(d)} for i, d in zip(I[0], D[0])]
    return {"hits": hits}
