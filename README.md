# DocuMind AI — Multimodal Document Intelligence Platform

This version adapts the pipeline in `project nn dl.ipynb` into the existing React + FastAPI application.

## Architecture

1. **Document parsing:** PyMuPDF extracts PDF text, embedded images and vector drawings; pdfplumber extracts tables. DOCX/TXT and image uploads are also supported.
2. **Visual interpretation:** Qwen2-VL-2B-Instruct describes charts, diagrams, scanned text and images. Retrieved visual chunks can be passed to Qwen again when answering.
3. **Dense retrieval:** BAAI/bge-small-en-v1.5 creates embeddings; FAISS performs cosine-style similarity search using normalized vectors and inner product.
4. **Sparse retrieval:** BM25 retrieves exact terms, names and numbers.
5. **Fusion + reranking:** Reciprocal Rank Fusion combines dense and sparse rankings; `cross-encoder/ms-marco-MiniLM-L-6-v2` reranks candidates.
6. **Answer generation:** Qwen2-VL generates a grounded response with chunk/page citations. Groq is no longer used.

**Important model note:** the notebook loads these models from pretrained model repositories with `from_pretrained()`. The notebook does not show a training/fine-tuning loop or a custom checkpoint. If you trained your own weights separately, export that checkpoint and update the relevant model ID/path in `.env`.

## Hardware

Use Google Colab with **Runtime → Change runtime type → T4 GPU** (or better) for testing the complete Qwen2-VL pipeline. Check that the notebook prints `Device: cuda`. The uploaded notebook output showed `Device: cpu`, which means its Qwen model was running on CPU, not GPU.

A laptop with a GTX 1650 (typically 4 GB VRAM) is not a practical target for loading Qwen2-VL-2B plus the embedding and reranking models together. CPU mode may work with sufficient system RAM but will be slow. Cloud deployment with Qwen2-VL needs a GPU-capable host; a basic free CPU web host is unlikely to run it reliably.

## Run locally (Windows)

1. Install Python 3.10/3.11 and Node.js 20+.
2. Create and activate an environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

3. Copy `.env.example` to `.env` and keep the listed model IDs. The app reads these environment variables when the backend starts. (For PowerShell, set them in the same terminal before starting the backend, or use a dotenv loader if you want automatic `.env` loading.)
4. Start the backend:

```powershell
uvicorn backend.app:app --reload --port 8000
```

The first run downloads Qwen2-VL-2B-Instruct (several GB), BGE and the cross-encoder. Keep the terminal open and allow the model downloads to finish.

5. In a second terminal, start the frontend:

```powershell
cd frontend
npm install
```

Create `frontend/.env` with:

```env
VITE_API_URL=http://localhost:8000
```

Then run:

```powershell
npm run dev
```

Open the Vite URL shown in the terminal (normally http://localhost:5173).

## Model configuration

Set these variables before starting FastAPI to use alternate model IDs or local model directories:

```powershell
$env:VLM_MODEL="Qwen/Qwen2-VL-2B-Instruct"
$env:EMBEDDING_MODEL="BAAI/bge-small-en-v1.5"
$env:RERANK_MODEL="cross-encoder/ms-marco-MiniLM-L-6-v2"
uvicorn backend.app:app --reload --port 8000
```

If you have a fine-tuned Hugging Face-compatible checkpoint, point the relevant variable at its local directory or repository ID. The checkpoint must be compatible with that model class and include the required config/tokenizer/processor files.

## API

- `GET /api/health` — reports device and model IDs.
- `GET /api/documents` — lists indexed documents.
- `POST /api/upload` — multipart upload (`files`) for PDF, DOCX, TXT and images.
- `POST /api/ask` — JSON body such as `{"question":"What does the chart show?","top_k":5}`.
- `DELETE /api/documents/{doc_id}` — removes a document and rebuilds the in-memory index.

## Current limitations

- Chunks, FAISS index and document metadata are held in memory; a backend restart clears the index. Uploaded files are stored locally under `backend/data/uploads`.
- This is a single-user demo: no authentication, rate limiting or tenant isolation. Do not expose it publicly with private documents.
- Qwen2-VL inference is resource-intensive. For production, run the VLM on a dedicated GPU inference service and call it from FastAPI; persist metadata/indexes in a database/vector store and files in object storage.
- The notebook itself demonstrates pretrained-model inference, not custom model training. Add your own checkpoint only if you have separately trained/fine-tuned one.
