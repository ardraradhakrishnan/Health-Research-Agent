"""
FastAPI Web Interface — Health Research Agent
Run with: uvicorn api:app --reload

Provides a simple REST API so you can call the agent from any frontend.
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel
import asyncio
import json
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from agent.orchestrator import run_agent, run_agent_stream

app = FastAPI(
    title="Health Research Agent",
    description="AI agent that researches health conditions using PubMed and clinical guidelines",
    version="1.0.0"
)


class ResearchRequest(BaseModel):
    query: str
    verbose: bool = False


class ResearchResponse(BaseModel):
    condition: str
    formatted_report: str
    doctor_questions: list[str]
    red_flags: list[str]
    treatment_count: int
    generated_at: str


@app.post("/research", response_model=ResearchResponse)
async def research_condition(request: ResearchRequest):
    """
    Research a health condition or symptom.

    Example request body:
    {
        "query": "I've been having chronic knee pain after running, what are my treatment options?"
    }
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if len(request.query) > 500:
        raise HTTPException(status_code=400, detail="Query too long (max 500 chars)")

    report = await run_agent(request.query, verbose=request.verbose)

    if "error" in report:
        raise HTTPException(status_code=500, detail=report["error"])

    return ResearchResponse(**report)


@app.post("/research/stream")
async def research_condition_stream(request: ResearchRequest):
    """
    Research a health condition and stream real-time progress events using Server-Sent Events (SSE).
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    if len(request.query) > 500:
        raise HTTPException(status_code=400, detail="Query too long (max 500 chars)")

    async def event_generator():
        try:
            async for event in run_agent_stream(request.query):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'event': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/health")
async def health_check():
    return {"status": "ok", "agent": "health-research-agent", "version": "1.0.0"}


@app.get("/")
async def root():
    index_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {
        "message": "Health Research Agent API (Static UI dashboard not found)",
        "docs": "/docs",
        "endpoint": "POST /research"
    }
