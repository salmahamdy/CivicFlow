from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Optional
import uuid
import os

import guide_agent
from agent import run_until_approval, resume_after_approval, get_session_state

app = FastAPI(title="CivicFlow", description="AI-powered business registration assistant")

# Serve frontend
frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend")
app.mount("/static", StaticFiles(directory=frontend_path), name="static")


@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(frontend_path, "index.html"))


# ─── Request / Response Models ───────────────────────────────────────────────

class StartRequest(BaseModel):
    request: str

class ApprovalRequest(BaseModel):
    session_id: str
    approved: bool

class AskRequest(BaseModel):
    message: str = Field("", max_length=1000)
    session_id: Optional[str] = Field(None, max_length=64)   # leave out to start a new conversation
    choice: Optional[str] = Field(None, max_length=64)       # value of a clicked option

class SummaryRequest(BaseModel):
    session_id: str = Field(max_length=64)
    turn: int


# ─── API Routes ───────────────────────────────────────────────────────────────

@app.post("/api/start")
def start_registration(body: StartRequest):
    """Start the registration pipeline. Returns session_id and intermediate steps."""
    session_id = str(uuid.uuid4())[:8]
    result = run_until_approval(session_id, body.request)
    return {"session_id": session_id, **result}


@app.post("/api/approve")
def approve_submission(body: ApprovalRequest):
    """Resume the pipeline after human approval or rejection."""
    state = get_session_state(body.session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Session not found")

    result = resume_after_approval(body.session_id, body.approved)
    return result


@app.get("/api/session/{session_id}")
def get_session(session_id: str):
    """Get current session state."""
    state = get_session_state(session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Session not found")
    return state


# ─── Questions answered from the GAFI guide ───────────────────────────────────

@app.post("/api/ask")
def ask_guide(body: AskRequest):
    """One turn of the guide conversation: evidence with pages, a question back, or "not covered"."""
    if body.choice is None and not body.message.strip():
        raise HTTPException(status_code=422, detail="Write a question first")
    session_id = body.session_id or str(uuid.uuid4())
    try:
        return {"session_id": session_id, **guide_agent.ask(session_id, body.message.strip(), body.choice)}
    except guide_agent.ExpiredChat:
        raise HTTPException(status_code=409, detail="This question has expired. Please ask it again.")
    except guide_agent.GuideUnavailable as e:
        raise HTTPException(status_code=503, detail=f"The guide index is not ready: {e}")


@app.post("/api/ask/summary")
def summarize_answer(body: SummaryRequest):
    """Optional short summary of the latest answer. Slow with a local model, so the page asks for it separately."""
    try:
        return guide_agent.summarize(body.session_id, body.turn)
    except guide_agent.ExpiredChat:
        raise HTTPException(status_code=409, detail="A newer answer replaced this one.")
