---
title: Pawan Portfolio Chatbot
emoji: 💬
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Pawan Portfolio RAG Chatbot
data/mydata.txt -> chunker -> FAISS + all-MiniLM-L6-v2 -> FastAPI -> Groq LLM

## Run locally
    source venv/bin/activate
    pip install -r requirements.txt
    python build_index.py
    cp .env.example .env   # add GROQ_API_KEY
    uvicorn main:app --reload --port 8000
Open http://localhost:8000 (widget) and http://localhost:8000/health.

## Deploy backend (Hugging Face Spaces, Docker SDK, or Render)
Push this folder; set secrets GROQ_API_KEY and ALLOWED_ORIGINS (your frontend URL). Port 7860 (HF) / $PORT (Render: change CMD).

## Deploy frontend (Vercel/Netlify)
Copy the widget from frontend-example.html into your site and set `window.CHATBOT_API_URL = "https://your-backend-url"` before the script.
