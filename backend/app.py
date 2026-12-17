"""DocuMind AI: multimodal PDF RAG (BGE + FAISS + BM25 + CrossEncoder + Qwen2-VL)."""
import io, os, re, uuid, shutil
import requests
from pathlib import Path
from typing import Optional

import fitz
import faiss
import numpy as np
import pdfplumber
import torch
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from docx import Document as DocxDocument

BASE = Path(__file__).resolve().parent
load_dotenv(BASE.parent / ".env")
DATA, UPLOADS, STATIC = BASE / "data", BASE / "data" / "uploads", BASE / "static"
DATA.mkdir(exist_ok=True); UPLOADS.mkdir(parents=True, exist_ok=True)
COLAB_URL = os.getenv("COLAB_API_URL", "").rstrip("/")
COLAB_TOKEN = os.getenv("COLAB_API_TOKEN", "")

def colab_request(method, endpoint, **kwargs):
    if not COLAB_URL or not COLAB_TOKEN:
        raise HTTPException(503, "Set COLAB_API_URL and COLAB_API_TOKEN in .env")
    try:
        response = requests.request(
            method, COLAB_URL + endpoint, timeout=600,
            headers={"X-DocuMind-Token": COLAB_TOKEN, "ngrok-skip-browser-warning": "true"}, **kwargs
        )
    except requests.RequestException as exc:
        raise HTTPException(503, f"Colab is unreachable. Restart its runtime/tunnel: {exc}")
    if not response.ok:
        raise HTTPException(response.status_code, response.text[:500])
    return response.json()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VLM_ID = os.getenv("VLM_MODEL", "Qwen/Qwen2-VL-2B-Instruct")
EMBED_ID = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_ID = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CHUNK_WORDS, CHUNK_OVERLAP = 180, 40
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MIN_IMG_SIDE, VECTOR_FIG_THRESHOLD = 120, 40

# Models are loaded lazily on first ingestion/query to keep API import lightweight.
embedder = None
reranker = None
vlm = None
processor = None
chunks = []
faiss_index = None
bm25 = None
documents = {}

app = FastAPI(title="DocuMind AI - Multimodal RAG", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

class AskRequest(BaseModel):
    question: str
    top_k: int = 5


def load_retrieval_models():
    global embedder, reranker
    if embedder is None:
        embedder = SentenceTransformer(EMBED_ID, device=DEVICE)
    if reranker is None:
        reranker = CrossEncoder(RERANK_ID, device=DEVICE)


def load_vlm():
    global vlm, processor
    if vlm is None:
        dtype = torch.float16 if DEVICE == "cuda" else torch.float32
        kwargs = {"torch_dtype": dtype}
        if DEVICE == "cuda":
            kwargs["device_map"] = "auto"
        vlm = Qwen2VLForConditionalGeneration.from_pretrained(VLM_ID, **kwargs)
        if DEVICE == "cpu":
            vlm.to("cpu")
        processor = AutoProcessor.from_pretrained(
            VLM_ID, min_pixels=256 * 28 * 28, max_pixels=768 * 28 * 28
        )
        vlm.eval()
    return vlm


@torch.inference_mode()
def vlm_generate(prompt: str, images=None, max_new_tokens=350):
    load_vlm()
    images = images or []
    content = ([{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}])
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images or None, padding=True, return_tensors="pt")
    # Keep inputs on the model's active device. For device_map='auto', model.device is supported by HF.
    inputs = inputs.to(vlm.device)
    output = vlm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new_tokens = output[:, inputs.input_ids.shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def clean_text(text):
    return re.sub(r"\s+", " ", text or "").strip()


def split_text(text, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    words = text.split(); step = max(1, size - overlap)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step) if words[i:i + size]]


def table_to_markdown(rows):
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in rows if r]
    if not rows: return ""
    width = max(map(len, rows)); rows = [r + [""] * (width-len(r)) for r in rows]
    return "| " + " | ".join(rows[0]) + " |\n|" + "---|" * width + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows[1:])


def extract_page_images(doc, page):
    found = []
    for info in page.get_images(full=True):
        try:
            pix = fitz.Pixmap(doc, info[0])
            if pix.n - pix.alpha >= 4: pix = fitz.Pixmap(fitz.csRGB, pix)
            image = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            if min(image.size) >= MIN_IMG_SIDE: found.append(image)
        except Exception as exc:
            print("Skipping embedded image:", exc)
    return found


def render_page(page, dpi=130):
    pix = page.get_pixmap(dpi=dpi)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def interpret_image(image):
    prompt = """Analyze this document image. First classify it as CHART, DIAGRAM, TABLE_IMAGE, PHOTO, or SCANNED_TEXT. For charts, report title, axes, units, series, visible values and trends. For diagrams, list components and connections. For tables/scanned text, transcribe visible content. For photos, describe visible content. Be factual; do not invent values."""
    description = vlm_generate(prompt, [image], max_new_tokens=350)
    first = description.split("\n")[0].upper()
    return ("chart" if "CHART" in first else "image"), description


def add_chunk(target, page, modality, content, image=None):
    if content.strip():
        target.append({"id": len(target), "page": page, "modality": modality,
                       "content": content.strip(), "image": image})


def extract_pdf(path):
    output = []
    doc = fitz.open(str(path))
    with pdfplumber.open(str(path)) as plumber:
        for pno in range(len(doc)):
            page = doc[pno]
            text = page.get_text("text").strip()
            for part in split_text(text): add_chunk(output, pno + 1, "text", part)
            for table in plumber.pages[pno].extract_tables():
                md = table_to_markdown(table)
                add_chunk(output, pno + 1, "table", md)
            page_images = extract_page_images(doc, page)
            for image in page_images:
                modality, description = interpret_image(image)
                add_chunk(output, pno + 1, modality, description, image)
            # Vector-only charts (e.g. exported from Excel) have no embedded bitmap.
            if not page_images and len(page.get_drawings()) > VECTOR_FIG_THRESHOLD:
                image = render_page(page)
                modality, description = interpret_image(image)
                add_chunk(output, pno + 1, modality, description, image)
    doc.close()
    return output


def extract_file(path, filename):
    ext = Path(filename).suffix.lower()
    if ext == ".pdf": return extract_pdf(path)
    output = []
    if ext == ".docx":
        doc = DocxDocument(str(path))
        text = "\n".join(p.text for p in doc.paragraphs)
        for part in split_text(text): add_chunk(output, 1, "text", part)
        for table in doc.tables:
            rows = [[cell.text for cell in row.cells] for row in table.rows]
            add_chunk(output, 1, "table", table_to_markdown(rows))
    elif ext == ".txt":
        for part in split_text(path.read_text(encoding="utf-8", errors="ignore")):
            add_chunk(output, 1, "text", part)
    elif ext in {".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"}:
        image = Image.open(path).convert("RGB")
        modality, description = interpret_image(image)
        add_chunk(output, 1, modality, description, image)
    else:
        raise ValueError("Supported formats: PDF, DOCX, TXT, PNG, JPG, TIFF, WEBP")
    return output


def rebuild_index():
    global faiss_index, bm25
    if not chunks:
        faiss_index = bm25 = None
        return
    load_retrieval_models()
    texts = [f"[{c['modality']}] {c['content']}" for c in chunks]
    vectors = embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                              show_progress_bar=False).astype("float32")
    faiss_index = faiss.IndexFlatIP(vectors.shape[1])
    faiss_index.add(vectors)
    bm25 = BM25Okapi([re.findall(r"\w+", t.lower()) for t in texts])


def retrieve(question, top_k=5, candidates=20):
    if not chunks or faiss_index is None: return []
    count = min(candidates, len(chunks))
    query_vec = embedder.encode([BGE_QUERY_PREFIX + question], normalize_embeddings=True,
                                convert_to_numpy=True).astype("float32")
    _, dense_ids = faiss_index.search(query_vec, count)
    sparse_scores = bm25.get_scores(re.findall(r"\w+", question.lower()))
    sparse_ids = np.argsort(sparse_scores)[::-1][:count].tolist()
    fused = {}
    for ranking in (dense_ids[0].tolist(), sparse_ids):
        for rank, idx in enumerate(ranking):
            if idx >= 0: fused[idx] = fused.get(idx, 0.0) + 1.0 / (60 + rank + 1)
    pool = sorted(fused, key=fused.get, reverse=True)[:count]
    pairs = [(question, chunks[i]["content"][:1500]) for i in pool]
    scores = reranker.predict(pairs)
    order = np.argsort(scores)[::-1][:max(1, min(top_k, 10))]
    return [{**chunks[pool[int(j)]], "score": float(scores[int(j)])} for j in order]


ANSWER_PROMPT = """You are a careful document analyst. Answer using ONLY the supplied document context and attached document visuals. Cite claims inline using the exact chunk tags, for example [#3]. If the answer is absent, say you could not find it. Quote table/chart numbers exactly. Do not invent facts.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"""


def make_answer(question, hits):
    if not hits:
        return "I couldn't find relevant information in the uploaded documents."
    context = "\n\n".join(f"[#{h['id']} | page {h['page']} | {h['modality']}]\n{h['content']}" for h in hits)
    images = [h["image"] for h in hits if h.get("image") is not None][:2]
    return vlm_generate(ANSWER_PROMPT.format(context=context, question=question), images, max_new_tokens=350)


@app.get("/api/health")
def health():
    if COLAB_URL:
        return colab_request("GET", "/health")
    return {"status": "ok", "device": DEVICE, "documents": len(documents), "chunks": len(chunks),
            "embedding_model": EMBED_ID, "reranker_model": RERANK_ID,
            "generation_model": VLM_ID, "pipeline": "BGE + FAISS + BM25 + CrossEncoder + Qwen2-VL"}

@app.get("/api/documents")
def list_documents():
    if COLAB_URL:
        return colab_request("GET", "/documents")
    return {"documents": list(documents.values()), "chunks": len(chunks)}

@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    if COLAB_URL:
        outgoing = []
        for f in files:
            outgoing.append(("files", (Path(f.filename or "upload.pdf").name,
                                       await f.read(), f.content_type or "application/pdf")))
        return colab_request("POST", "/upload", files=outgoing)
    added = []
    allowed = {".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"}
    for file in files:
        filename = Path(file.filename or "upload").name
        ext = Path(filename).suffix.lower()
        if ext not in allowed: continue
        doc_id = str(uuid.uuid4()); target = UPLOADS / f"{doc_id}{ext}"
        with target.open("wb") as stream: shutil.copyfileobj(file.file, stream)
        try:
            extracted = extract_file(target, filename)
            if not extracted:
                target.unlink(missing_ok=True); continue
            # Give chunks globally unique ids while retaining a stable source document id.
            for item in extracted:
                item["doc_id"] = doc_id; item["filename"] = filename
                item["id"] = len(chunks)
            chunks.extend(extracted)
            meta = {"id": doc_id, "name": filename, "type": ext[1:].upper(),
                    "chunks": len(extracted), "size": target.stat().st_size}
            documents[doc_id] = meta; added.append(meta)
        except Exception as exc:
            target.unlink(missing_ok=True)
            print("Ingestion error:", filename, repr(exc))
    rebuild_index()
    return {"uploaded": added, "total_documents": len(documents), "total_chunks": len(chunks)}

@app.post("/api/ask")
def ask(payload: AskRequest):
    if COLAB_URL:
        return colab_request("POST", "/ask", json=payload.model_dump())
    question = payload.question.strip()
    if len(question) < 3: raise HTTPException(400, "Please enter a longer question.")
    hits = retrieve(question, payload.top_k)
    try:
        answer = make_answer(question, hits)
    except Exception as exc:
        print("Qwen inference error:", repr(exc))
        raise HTTPException(503, "The Qwen model could not generate an answer. Check GPU/RAM and backend logs.")
    return {"answer": answer,
            "sources": [{"filename": h.get("filename", "Unknown"), "page": h["page"],
                         "text": h["content"][:650], "modality": h["modality"],
                         "chunk_id": h["id"], "score": round(h["score"], 4)} for h in hits],
            "retrieved": len(hits)}

@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    if COLAB_URL:
        return colab_request("DELETE", f"/documents/{doc_id}")
    if doc_id not in documents: raise HTTPException(404, "Document not found")
    documents.pop(doc_id)
    chunks[:] = [c for c in chunks if c.get("doc_id") != doc_id]
    for i, chunk in enumerate(chunks): chunk["id"] = i
    for path in UPLOADS.glob(f"{doc_id}.*"): path.unlink(missing_ok=True)
    rebuild_index()
    return {"deleted": True}

if STATIC.exists():
    app.mount("/", StaticFiles(directory=str(STATIC), html=True), name="static")
