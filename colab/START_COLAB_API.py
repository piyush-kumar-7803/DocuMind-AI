# RUN THIS AS A NEW CELL AFTER YOUR ORIGINAL NOTEBOOK'S MODEL + FUNCTION CELLS.
# Run your original notebook first, then run this cell.
!pip -q install fastapi uvicorn pyngrok python-multipart nest_asyncio

import os, uuid, tempfile, threading, secrets, getpass
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, Header
from pydantic import BaseModel
from pyngrok import ngrok
import uvicorn
import nest_asyncio

# Required: create a free ngrok account and copy your authtoken from dashboard.ngrok.com.
NGROK_AUTH_TOKEN = getpass.getpass("Paste your ngrok authtoken (hidden): ").strip()
ngrok.set_auth_token(NGROK_AUTH_TOKEN)

# A shared secret protects the Colab endpoint. Copy this into the website backend .env.
API_TOKEN = secrets.token_urlsafe(32)
print("COLAB_API_TOKEN =", API_TOKEN)

api = FastAPI(title="DocuMind Colab Inference")
colab_docs = {}
colab_chunks = []

def require_token(x_documind_token: str | None = Header(default=None)):
    if not secrets.compare_digest(x_documind_token or "", API_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid API token")

class AskPayload(BaseModel):
    question: str
    top_k: int = 5

def rebuild():
    global colab_index
    colab_index = HybridIndex(colab_chunks) if colab_chunks else None

colab_index = None

@api.get("/health")
def health(x_documind_token: str | None = Header(default=None)):
    require_token(x_documind_token)
    return {"status":"ok","device":DEVICE,"documents":len(colab_docs),
            "chunks":len(colab_chunks),"generation_model":VLM_ID,
            "embedding_model":EMBED_ID,"reranker_model":RERANK_ID,
            "pipeline":"Colab: BGE + FAISS + BM25 + CrossEncoder + Qwen2-VL"}

@api.get("/documents")
def documents(x_documind_token: str | None = Header(default=None)):
    require_token(x_documind_token)
    return {"documents":list(colab_docs.values()),"chunks":len(colab_chunks)}

@api.post("/upload")
async def upload(files: list[UploadFile] = File(...),
                 x_documind_token: str | None = Header(default=None)):
    require_token(x_documind_token)
    uploaded=[]
    for f in files:
        if not (f.filename or "").lower().endswith(".pdf"):
            raise HTTPException(400, "This Colab notebook currently supports PDF uploads only.")
        doc_id = str(uuid.uuid4())
        content = await f.read()
        if len(content) > 20*1024*1024:
            raise HTTPException(413, "PDF limit is 20 MB")
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(content)
            path=tmp.name
        try:
            new_chunks=build_chunks(path)
            # The notebook's Chunk is a dataclass with id/page/modality/content/image.
            for c in new_chunks:
                c.id=len(colab_chunks)
                colab_chunks.append(c)
            meta={"id":doc_id,"name":Path(f.filename).name,"type":"PDF",
                  "chunks":len(new_chunks),"size":len(content)}
            colab_docs[doc_id]={"meta":meta,"chunk_ids":{id(c) for c in new_chunks}}
            uploaded.append(meta)
        finally:
            os.unlink(path)
    rebuild()
    return {"uploaded":uploaded,"total_documents":len(colab_docs),"total_chunks":len(colab_chunks)}

@api.post("/ask")
def ask(payload: AskPayload, x_documind_token: str | None = Header(default=None)):
    require_token(x_documind_token)
    if colab_index is None:
        raise HTTPException(400,"Upload a PDF first.")
    hits=colab_index.search(payload.question, top_k=payload.top_k)
    context="\n\n".join(f"[#{c.id} | page {c.page} | {c.modality}]\n{c.content}" for c in hits)
    images=[c.image for c in hits if c.image is not None][:2]
    answer=vlm_generate(ANSWER_PROMPT.format(context=context, question=payload.question),
                        images, max_new_tokens=350)
    return {"answer":answer,"retrieved":len(hits),
            "sources":[{"filename":next((d["meta"]["name"] for d in colab_docs.values()
                                         if id(c) in d["chunk_ids"]),"Document"),
                        "page":c.page,"text":c.content[:650],"modality":c.modality,
                        "chunk_id":c.id,"score":0.0} for c in hits]}

@api.delete("/documents/{doc_id}")
def delete(doc_id: str, x_documind_token: str | None = Header(default=None)):
    require_token(x_documind_token)
    if doc_id not in colab_docs: raise HTTPException(404,"Document not found")
    ids=colab_docs.pop(doc_id)["chunk_ids"]
    colab_chunks[:]=[c for c in colab_chunks if id(c) not in ids]
    for i,c in enumerate(colab_chunks): c.id=i
    rebuild()
    return {"deleted":True}

# Start API server and expose it over HTTPS.
nest_asyncio.apply()
threading.Thread(target=lambda: uvicorn.run(api,host="0.0.0.0",port=8001,log_level="info"),
                 daemon=True).start()
ngrok.kill()
tunnel=ngrok.connect(8001, bind_tls=True)
print("COLAB_API_URL =", tunnel.public_url)
print("Keep this Colab runtime running while using your website.")
