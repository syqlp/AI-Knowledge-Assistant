# api/deepseek_routes.py
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Dict, Optional

router = APIRouter()

class ChatRequest(BaseModel):
    query: str
    model: str = "mock"
    api_key: str = ""
    top_k: int = 3
    temperature: float = 0.7

class ChatResponse(BaseModel):
    success: bool
    answer: str
    model: str
    sources: List[Dict] = []
    error: Optional[str] = None

@router.get("/models")
async def list_models():
    """列出可用模型"""
    return {
        "models": [
            {"id": "mock", "name": "模拟模式", "description": "无需API Key的测试模式"},
            {"id": "deepseek-chat", "name": "DeepSeek Chat", "description": "需要配置API Key"}
        ]
    }

@router.post("/chat")
async def chat(request: ChatRequest):
    """聊天接口"""
    return {
        "success": True,
        "answer": f"【模拟回答】问题：{request.query}",
        "model": request.model,
        "sources": []
    }