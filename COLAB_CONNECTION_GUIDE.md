# Connect your Google Colab model to DocuMind website

This is a **temporary live connection**, not permanent model hosting.
The Colab notebook runs the model, retrieval, and PDF ingestion.
Your FastAPI website forwards `/api/health`, `/api/documents`, `/api/upload`,
`/api/ask`, and document deletion to Colab using a shared secret.
React still talks only to your own FastAPI backend.

## A. In Google Colab
1. Open your original `project nn dl.ipynb`.
2. Runtime > Change runtime type > T4 GPU (if available).
3. Run the original notebook until all its models and functions are loaded.
   If the original Gradio demo launches, that is fine; the new service is separate.
4. Create a NEW code cell at the bottom.
5. Paste **all contents** of `colab/START_COLAB_API.py` into that cell and run it.
6. Get a free ngrok account and authtoken from https://dashboard.ngrok.com/get-started/your-authtoken.
   Paste the authtoken into the hidden prompt in Colab.
7. Colab prints `COLAB_API_URL` (https://....ngrok-free.app) and
   `COLAB_API_TOKEN` (a randomly generated secret). Keep both private.

## B. In your website backend
1. Open the project root `.env` (create it from `.env.example` if needed).
2. Set:
   COLAB_API_URL=https://YOUR-ACTUAL-NGROK-URL
   COLAB_API_TOKEN=YOUR-PRINTED-COLAB-API-TOKEN
3. From project root: `pip install -r requirements.txt`
4. Run: `uvicorn backend.app:app --reload --port 8000`
5. Check `http://localhost:8000/api/health` (look for pipeline starting `Colab:`).
6. Run React as before: `cd frontend`, `npm install`, `npm run dev`.
   For local Vite, create `frontend/.env` with `VITE_API_URL=http://localhost:8000`.
7. Upload a PDF in the website, wait for Colab to process, and ask a question.

## C. What to expect
- Only PDF uploads are supported by this exact Colab notebook's ingestion code.
- A new Colab runtime resets the index and uploaded documents.
- Colab sleeps/disconnects and the tunnel URL can change. Restart cell and update `.env`.
- Colab model load, PDF captioning, and embedding can take several minutes.
- This does not work if Colab has no live runtime, or if the website backend cannot
  reach the public ngrok URL.
- This is a development/demo setup. It is NOT secure enough for a public multi-user
  document service: no per-user separation, no persistence, no rate limits, and a
  public tunnel. Never upload confidential documents. Do not commit `.env` or tokens.
- If your website is deployed, configure the two env vars on your website backend host
  instead of only setting them on your local laptop.
- Do not share your ngrok authtoken or COLAB_API_TOKEN.
