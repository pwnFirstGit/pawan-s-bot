# Pawan Portfolio RAG Chatbot

A grounded AI chatbot for Pawan Dangi's portfolio. Visitors can ask about Pawan's education, experience, technical skills, projects, and achievements. The application retrieves relevant portfolio content, sends only that context to an LLM, and displays the answer together with its source titles.

**Live demo:** [pawanbot-nhvr8pdb.manus.space](https://pawanbot-nhvr8pdb.manus.space)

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
```

## RAG Pipeline

![RAG pipeline diagram](assets/pipeline.png)

1. Portfolio content is stored as structured chunks with titles and categories.
2. The visitor submits a question through the chat interface.
3. The API validates the input and checks the IP-based rate limit.
4. The retriever tokenizes the question, removes common stop words, expands useful synonyms, and scores all 48 chunks.
5. The four highest-scoring chunks are selected, with title matches receiving additional weight.
6. A grounded prompt is created from the system rules, retrieved context, and visitor question.
7. The Manus built-in LLM generates a concise answer using the supplied context.
8. The UI renders the answer and the source titles used for retrieval.
9. If no relevant context is found, the chatbot returns a fallback instead of inventing a portfolio fact.

## Technology Stack

### Frontend

- React 19
- Vite 7
- TypeScript
- Tailwind CSS 4
- wouter
- TanStack Query through tRPC
- Streamdown for Markdown rendering
- lucide-react for icons

### Backend

- Node.js 22
- Express
- tRPC 11
- TypeScript
- Zod

### Retrieval and AI

- BM25-style keyword ranking in `server/rag.ts`
- Synonym expansion for skills, projects, education, experience, hobbies, and achievements
- 48 portfolio chunks in `server/chunks.json`
- Manus built-in OpenAI-compatible LLM API using `gemini-3.8-flash`

### Deployment

- Manus WebDev
- Docker
- pnpm 10
- Public `manus.space` deployment

## Repository Structure

```text
client/
  src/pages/Home.tsx       Chat interface and conversation state
  src/App.tsx              Routes and application providers
  src/index.css            Theme and global styles
server/
  rag.ts                   Retrieval, prompting, and LLM integration
  routers.ts               tRPC endpoint, validation, and rate limiting
  chunks.json              Portfolio knowledge base
  _core/                   Manus platform helpers
shared/
  const.ts                 Shared constants
assets/
  chatbot-preview.png      Screenshot of the live chatbot
  pawan-chatbot-demo.mp4   Ten-second demo video
  architecture.png         System architecture diagram
  pipeline.png              RAG pipeline diagram
Dockerfile                 Production container definition
package.json               Scripts and dependencies
```

## Run Locally

### Requirements

- Node.js 22 or newer
- pnpm 10 or newer
- A configured Manus WebDev project for the built-in LLM environment

### Install and start

```bash
pnpm install
pnpm dev
```

The development server listens on port `3000` by default.

### Validate and build

```bash
pnpm check
pnpm build
pnpm start
```

The server respects the `PORT` environment variable when supplied by a hosting provider.

## Environment Variables

Do not commit API keys, `.env` files, or platform credentials to GitHub. The published Manus project receives its LLM configuration from the server-side Manus environment.

For another hosting environment, configure the equivalent server-side variables required by that platform. Keep all credentials on the backend; the browser should never receive an LLM key.

## Original Python Version

The project originally used a Python/FastAPI RAG implementation:

```text
data/mydata.txt
      |
      v
LangChain text splitting
      |
      v
all-MiniLM-L6-v2 embeddings + FAISS index
      |
      v
FastAPI /ask endpoint
      |
      v
Groq-compatible LLM
```

The published Manus version uses BM25 retrieval instead of FAISS because it runs as a Node.js application in the Manus hosting environment. Both versions follow the same grounded-answer principle and use the same portfolio knowledge.

## Example Questions

- What are Pawan's technical skills?
- Where did Pawan study?
- Tell me about Pawan's projects.
- What was Pawan's internship experience?
- What are Pawan's achievements?
- Where was Pawan born?

## Security and Reliability

- API credentials remain server-side and are not bundled into the frontend.
- The system prompt instructs the model not to invent portfolio facts.
- Out-of-scope questions receive a grounded fallback response.
- User input is validated before retrieval.
- Rate limiting helps reduce accidental or abusive overuse.
- Questions that can be answered by the retrieval fallback do not need an LLM call.
- LLM calls use the owner's Manus project/account credits; visitors do not use their own credits.

## Deployment

The application is configured for Manus WebDev deployment with a Dockerfile. A production deployment installs dependencies with pnpm, builds the Vite frontend and Express server, and starts the Node production server with the Manus runtime environment.

The current public deployment is:

**https://pawanbot-nhvr8pdb.manus.space**

## License

This is a personal portfolio project by Pawan Dangi. Add a license before redistributing the source code publicly.
