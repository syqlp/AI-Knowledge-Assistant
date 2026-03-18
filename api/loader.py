# api/loader.py
import pickle
import os
import sys
from pathlib import Path

# 全局变量
_vector_store = None

def get_vector_store():
    """获取向量库实例（延迟加载）"""
    global _vector_store
    if _vector_store is None:
        # 动态导入，确保在需要时才导入
        from backend.rag.vector_store import VectorStore
        project_root = Path(__file__).resolve().parents[1]
        vector_store_path = Path(os.getenv("VECTOR_STORE_PATH", project_root / "vector_store.pkl"))
        _vector_store = VectorStore.load(str(vector_store_path))
    return _vector_store

def reload_vector_store():
    """重新加载向量库"""
    global _vector_store
    _vector_store = None
    return get_vector_store()