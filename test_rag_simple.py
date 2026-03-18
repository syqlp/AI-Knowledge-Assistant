# test_rag_final.py
import requests
import json

base_url = "http://localhost:8000"

print("="*60)
print("🔍 测试 RAG 接口")
print("="*60)

# 1. 测试状态
print("\n1. 测试 /rag/status")
try:
    r = requests.get(f"{base_url}/rag/status")
    print(f"   状态码: {r.status_code}")
    if r.status_code == 200:
        print(f"   响应: {json.dumps(r.json(), ensure_ascii=False, indent=2)}")
    else:
        print(f"   错误: {r.text}")
except Exception as e:
    print(f"   异常: {e}")

# 2. 测试查询
print("\n2. 测试 /rag/query (模拟模式)")
try:
    data = {
        "query": "考勤制度有哪些规定？",
        "model_type": "mock",
        "top_k": 3
    }
    r = requests.post(
        f"{base_url}/rag/query",
        json=data,
        headers={"Content-Type": "application/json"}
    )
    print(f"   状态码: {r.status_code}")
    if r.status_code == 200:
        result = r.json()
        print(f"   成功: {result['success']}")
        print(f"   回答: {result['answer'][:200]}...")
        print(f"   文档数: {len(result['docs'])}")
        print(f"   耗时: {result['time']}秒")
    else:
        print(f"   错误: {r.text}")
except Exception as e:
    print(f"   异常: {e}")

# 3. 测试带 API Key 的查询（如果有）
print("\n3. 如果需要测试真实 DeepSeek，请取消下面的注释")
# data = {
#     "query": "考勤制度",
#     "model_type": "deepseek",
#     "api_key": "你的-api-key",
#     "top_k": 3
# }
# r = requests.post(f"{base_url}/rag/query", json=data)
# print(r.json())