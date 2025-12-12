"""FastAPI application for Hybrid RAG."""

import logging
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import json

from orchestrator import orchestrator
from session_manager import session_manager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    logger.info("Starting Hybrid RAG Backend")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Hybrid RAG Backend",
    description="Scalable RAG with Azure AI Search & Azure OpenAI",
    version="1.0.0",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    """Chat request model."""
    query: str = Field(..., min_length=1, description="User query")
    session_id: str | None = Field(None, description="Session ID for history")


class ChatResponse(BaseModel):
    """Chat response model."""
    response: str
    session_id: str


@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "Hybrid RAG Backend", "status": "running"}


@app.get("/health")
async def health():
    """Health check."""
    return {"status": "healthy"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat endpoint with session management.
    
    Request:
    ```json
    {
        "query": "What is RAG?",
        "session_id": "optional-session-id"
    }
    ```
    """
    try:
        # Get or create session ID
        session_id = request.session_id or str(uuid.uuid4())
        
        # Get conversation history
        history = await session_manager.get_history(session_id)
        
        # Get response from orchestrator
        response = await orchestrator.chat(request.query, history)
        
        # Update session
        await session_manager.add_message(session_id, "user", request.query)
        await session_manager.add_message(session_id, "assistant", response)
        
        return ChatResponse(response=response, session_id=session_id)
        
    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    Streaming chat endpoint with session management.
    
    Returns Server-Sent Events (SSE).
    """
    try:
        # Get or create session ID
        session_id = request.session_id or str(uuid.uuid4())
        
        # Get conversation history
        history = await session_manager.get_history(session_id)
        
        async def event_generator():
            """Generate SSE events."""
            try:
                # Send session ID first
                yield f"data: {json.dumps({'session_id': session_id, 'type': 'session'})}\n\n"
                
                full_response = ""
                async for chunk in orchestrator.chat_stream(request.query, history):
                    full_response += chunk
                    yield f"data: {json.dumps({'content': chunk, 'done': False})}\n\n"
                
                # Update session
                await session_manager.add_message(session_id, "user", request.query)
                await session_manager.add_message(session_id, "assistant", full_response)
                
                # Send completion
                yield f"data: {json.dumps({'content': '', 'done': True})}\n\n"
                
            except Exception as e:
                logger.error(f"Stream error: {e}", exc_info=True)
                yield f"data: {json.dumps({'error': str(e), 'done': True})}\n\n"
        
        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            }
        )
        
    except Exception as e:
        logger.error(f"Chat stream error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    """Clear a user session."""
    await session_manager.clear_session(session_id)
    return {"message": "Session cleared"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
