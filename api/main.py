# api/main.py
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
import time
import os
import sys
from pathlib import Path

from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.rag.vector_store import VectorStore
from api.deepseek_routes import router as deepseek_router
from api.rag_routes import router as rag_router  # 导入 RAG 路由

app = FastAPI(title="AI企业知识库问答系统")
start_time = time.time()

# 配置 CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "*"],  # 临时允许所有
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册所有路由（确保在 startup_event 之前）
app.include_router(deepseek_router, prefix="/deepseek", tags=["DeepSeek"])
app.include_router(rag_router)  # 确保这一行存在

# 全局变量
vs = None

@app.on_event("startup")
async def startup_event():
    global vs
    print("="*50)
    print("🚀 启动 AI 企业知识库问答系统")
    print("="*50)
    
    # 列出所有注册的路由（调试用）
    print("\n📋 已注册的路由:")
    for route in app.routes:
        if hasattr(route, 'methods') and hasattr(route, 'path'):
            print(f"   {route.methods} {route.path}")
    
    try:
        print("\n📚 正在加载向量库...")
        project_root = Path(__file__).resolve().parents[1]
        vector_store_path = Path(os.getenv("VECTOR_STORE_PATH", project_root / "vector_store.pkl"))
        vs = VectorStore.load(str(vector_store_path))
        print(f"✅ 向量库加载成功！共 {len(vs.docs)} 个文档")
    except Exception as e:
        print(f"❌ 加载失败：{e}")
        vs = None
    
    print("="*50)

@app.get("/")
async def root():
    return {
        "name": "AI企业知识库问答系统",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "chat": "/chat/knowledge_base_chat",
            "deepseek": "/deepseek/chat",
            "deepseek_models": "/deepseek/models",
            "rag_query": "/rag/query",  # 确认显示
            "rag_status": "/rag/status",
            "docs": "/docs"
        }
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy" if vs else "degraded",
        "documents_count": len(vs.docs) if vs else 0,
        "uptime": time.time() - start_time
    }

@app.get("/metrics")
async def metrics():
    """Prometheus 指标出口。"""
    data = generate_latest()
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)

@app.post("/chat/knowledge_base_chat")
async def knowledge_base_chat(request: dict):
    if vs is None:
        return {"success": False, "error": "向量库未加载", "docs": []}
    
    try:
        query = request.get("query", "")
        top_k = request.get("top_k", 3)
        results = vs.search(query, top_k=top_k)
        return {"success": True, "docs": results}
    except Exception as e:
        return {"success": False, "error": str(e), "docs": []}