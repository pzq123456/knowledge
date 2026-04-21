# app.py

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Any
from fastapi.middleware.cors import CORSMiddleware
from pydantic_ai.messages import ModelMessagesTypeAdapter
from src.rag_agent import technical_agent, RAGDeps

app = FastAPI(title="RAG Agent Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

deps = RAGDeps(debug=False)

class ChatRequest(BaseModel):
    message: str
    history: Optional[List[Any]] = [] 

class ChatCombinedResponse(BaseModel):
    answer: str
    sources: List[str]
    history: List[Any]

@app.post("/chat", response_model=ChatCombinedResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        validated_history = []
        if request.history:
            try:
                validated_history = ModelMessagesTypeAdapter.validate_python(request.history)
            except Exception:
                validated_history = []

        result = await technical_agent.run(
            request.message,
            deps=deps,
            message_history=validated_history
        )
        
        return {
            "answer": result.output.answer,
            "sources": result.output.sources,
            "history": ModelMessagesTypeAdapter.dump_python(result.all_messages())
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)