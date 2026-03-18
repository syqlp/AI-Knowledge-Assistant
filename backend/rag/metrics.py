from prometheus_client import Counter, Histogram

# 总请求量（区分成功/失败、是否命中缓存）
rag_requests_total = Counter(
    "rag_requests_total",
    "Total number of RAG requests",
    ["status", "cached"],
)

# 端到端请求耗时
rag_request_duration_seconds = Histogram(
    "rag_request_duration_seconds",
    "RAG request latency in seconds",
)

