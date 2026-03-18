# test_deepseek.py
import requests
import json
from dotenv import load_dotenv
import os

load_dotenv()

# 测试直接调用 DeepSeek API
print("="*50)
print("🔍 测试 DeepSeek API 直接调用")
print("="*50)

api_key = os.getenv("DEEPSEEK_API_KEY")
print(f"API Key: {api_key[:10]}...{api_key[-5:] if api_key else '未设置'}")

if not api_key:
    print("❌ 请在 .env 文件中设置 DEEPSEEK_API_KEY")
    exit()

headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}

data = {
    "model": "deepseek-chat",
    "messages": [
        {"role": "system", "content": "你是一个助手"},
        {"role": "user", "content": "你好，请简单介绍一下自己"}
    ],
    "temperature": 0.7
}

try:
    response = requests.post(
        "https://api.deepseek.com/v1/chat/completions",
        headers=headers,
        json=data,
        timeout=30
    )
    
    if response.status_code == 200:
        result = response.json()
        print(f"✅ API 调用成功")
        print(f"回答: {result['choices'][0]['message']['content']}")
    else:
        print(f"❌ API 调用失败: {response.status_code}")
        print(response.text)
except Exception as e:
    print(f"❌ 异常: {e}")

# 测试 RAG 接口
print("\n" + "="*50)
print("🔍 测试 RAG 接口（使用 DeepSeek）")
print("="*50)

url = "http://localhost:8000/rag/query"
data = {
    "query": "考勤制度有哪些规定？",
    "model_type": "deepseek",
    "api_key": api_key,  # 可以直接传，也可以让代码从环境变量读
    "top_k": 3,
    "temperature": 0.7
}

try:
    response = requests.post(url, json=data)
    if response.status_code == 200:
        result = response.json()
        print(f"✅ RAG 调用成功")
        print(f"回答: {result['answer']}")
        print(f"\n来源文档: {len(result['docs'])} 个")
        for i, doc in enumerate(result['docs'], 1):
            print(f"  {i}. {doc['name']} (相似度: {doc['score']:.2%})")
    else:
        print(f"❌ RAG 调用失败: {response.status_code}")
        print(response.text)
except Exception as e:
    print(f"❌ 异常: {e}")