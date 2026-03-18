## Observability (Prometheus + Grafana)

本项目后端暴露了 Prometheus 指标接口：

- `GET http://127.0.0.1:8000/metrics`

### 1. Prometheus（本地 Windows 运行）

1) 下载 Prometheus（Windows 版 zip），解压后进入 Prometheus 目录。

2) 将本仓库的 `observability/prometheus.yml` 复制到 Prometheus 解压目录（或直接用绝对路径引用）。

3) 启动 Prometheus（示例）：

```powershell
.\prometheus.exe --config.file="E:\RAG SYSTEM\AI-Knowledge-Assistant\observability\prometheus.yml"
```

4) 打开 Prometheus Web UI：

- `http://127.0.0.1:9090`

你可以在 Graph 页面里搜索：

- `rag_requests_total`
- `rag_request_duration_seconds_bucket`

### 2. Grafana（本地 Windows 运行）

1) 安装并启动 Grafana（Windows 安装包/zip 都可）。

2) 在 Grafana 中添加 Prometheus 数据源：

- URL 填：`http://127.0.0.1:9090`

3) 导入示例面板：

- 导入 `observability/grafana-dashboard-rag.json`
- 注意：导入后把面板里的数据源改成你实际的 Prometheus 数据源（或把 JSON 里的 `PROMETHEUS_DS_UID` 替换成实际 uid）。

### 3. 验证

1) 打开前端，多问几次 `/rag/query`（含缓存命中）。
2) 再看 Grafana 面板：
   - 请求速率
   - 缓存命中率
   - p50/p95/p99 延迟

