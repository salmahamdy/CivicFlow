# ⚙ CivicFlow

> AI-powered business registration assistant with a human-in-the-loop approval step.

CivicFlow automates the tedious parts of business registration — researching regulations, filling forms, validating data — while keeping a **human in control** before anything gets submitted.

---

## How it works

```
User Request → [Orchestrator] → [Researcher] → [Form Filler] → [Validator] → ⏸ Human Approval → [Submit]
```

1. **Orchestrator** — Plans the registration steps using a local LLM (via Ollama)
2. **Researcher** — Looks up relevant regulations and fees
3. **Form Filler** — Drafts the application automatically
4. **Validator** — Checks the form is complete
5. **⏸ Human Approval** — You review the form in the browser before anything is filed
6. **Submission** — Submits and returns a reference ID

---

## Ask the GAFI guide

The **Ask the guide** tab answers questions about investor services in English, Modern Standard Arabic and Egyptian Arabic.

```
Message → [Interpret] → [Retrieve] → [Present evidence | Ask back | Decline]
```

- Documents, steps and fees are shown in the guide's own words, with page numbers. Lines for other company types are marked.
- If the company type or law changes the answer, it asks, then completes the original question with your reply.
- A checklist is split into what everybody needs, what only some situations need, and what is for other company types. No line is removed.
- Follow-ups such as "and the fees?" or "so what exactly do I need?" keep the subject. Conversations are kept in memory until the server restarts.
- A language model can add a short summary. Each point covers one item of the guide. It is dropped if
  that item does not contain its numbers, or has a condition the point does not mention.
  This does not catch every mistake, so the guide text stays the reference.

Build the index once (see `isc_rag/README.md`), then choose who writes the summary:

| `CIVICFLOW_LLM` | Effect |
|---|---|
| `ollama` (default) | Local model, slower on a CPU |
| `groq` | Hosted model; also helps read unusual questions. Needs `GROQ_API_KEY`. The question and the evidence leave your computer |
| `none` | Guide text only |

API: `POST /api/ask` with `message` or `choice`, plus `session_id` after the first turn; `POST /api/ask/summary` with `session_id` and `turn`.

Tests: `cd backend && python -m pytest test_guide_agent.py`

The **Register a business** tab still uses the small demonstration knowledge base and a mock submission.

---

## Stack

| Layer    | Tech                        |
|----------|-----------------------------|
| Backend  | FastAPI + Uvicorn           |
| AI Agent | LangGraph + LangChain       |
| LLM      | Ollama (phi3.5, local)      |
| Frontend | Vanilla HTML/CSS/JS         |

The guide index is an on-disk Qdrant folder. No Docker needed, and no cloud service unless you choose Groq.

---

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com) running locally

```bash
# Pull the model
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M
```

---

## Setup

```bash
# Clone
git clone https://github.com/yourname/civicflow.git
cd civicflow

# Install dependencies
pip install -r requirements.txt

# Run
cd backend
uvicorn main:app --reload
```

Open [http://localhost:8000](http://localhost:8000)

---

## Project Structure

```
civicflow/
├── backend/
│   ├── main.py       # FastAPI routes
│   ├── agent.py      # LangGraph registration agent + session helpers
│   └── guide_agent.py  # LangGraph conversation over the GAFI guide
├── isc_rag/          # Guide pipeline, search and router
├── frontend/
│   └── index.html    # Single-file UI
├── requirements.txt
└── README.md
```


## License

MIT
