from backend.rag.vector_store import VectorStore

class RAGChain:
    """
    简单的 RAG 流程示例：
    - query: 用户问题
    - top_k: 返回文档数
    """
    def __init__(self, vector_store: VectorStore, llm_provider=None, api_key=None):
        self.vector_store = vector_store
        self.llm_provider = llm_provider
        self.api_key = api_key

    def ask(self, query, top_k=3):
        # 向量检索
        vector = [0]*768  # MVP测试用，实际用 EmbeddingModel.encode(query)
        docs = self.vector_store.search(vector, top_k=top_k)

        # LLM回答模拟
        answer = "这里是模拟回答，你可以替换为 DeepSeek API 调用"
        return answer, docs