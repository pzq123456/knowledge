from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional

from src.rag_agent import technical_agent, RAGDeps, RAGAnswer
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="RAG Agent Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # 允许所有来源，开发环境常用
    allow_methods=["*"],
    allow_headers=["*"],
)

deps = RAGDeps(debug=False)

class ChatRequest(BaseModel):
    message: str
    history: Optional[List] = [] 

@app.post("/chat", response_model=RAGAnswer)
async def chat_endpoint(request: ChatRequest):
    try:
        result = await technical_agent.run(
            request.message,
            deps=deps,
            message_history=request.history
        )
        
        return result.output

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)