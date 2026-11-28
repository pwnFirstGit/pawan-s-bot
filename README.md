# Pawan Portfolio RAG Chatbot

A grounded AI chatbot for Pawan Dangi's portfolio. Visitors can ask about Pawan's education, experience, technical skills, projects, and achievements. The application retrieves relevant portfolio content, sends only that context to an LLM, and displays the answer together with its source titles.

**Live demo:** [pawanbot-nhvr8pdb.manus.space](https://pawanbot-nhvr8pdb.manus.space )

![Pawan Portfolio Chatbot preview](assets/chatbot-preview.png)

[Watch the 10-second demo video](assets/pawan-chatbot-demo.mp4)

## Highlights

- Grounded answers over 48 portfolio knowledge chunks
- BM25-style retrieval with synonym expansion and title boosting
- Source titles displayed below every answer
- Suggested starter questions and Markdown-rendered responses
- Friendly fallback for questions outside the portfolio data
- Input validation from 2 to 500 characters
- Per-IP limit of 30 questions per hour
- Responsive dark interface for desktop and mobile
- Docker-ready Manus deployment

## Architecture

![Architecture diagram](assets/architecture.png)

The published implementation is a full-stack TypeScript application:

```text
Visitor browser
      |
      v
React + Vite + Tailwind chat interface
      |
      | HTTPS / tRPC
      v
Node.js + Express + tRPC API
      |
      +--> Zod validation and per-IP rate limit
      |
      +--> BM25 retrieval over server/chunks.json
      |       - stop-word removal
      |       - synonym expansion
      |       - title boosting
      |       - top-4 context chunks
      |
      +--> Grounded prompt
      |
      v
Manus built-in LLM: gemini-3.8-flash
      |
      v
Answer + source titles returned to the UI
