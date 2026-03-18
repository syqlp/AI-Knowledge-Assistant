# test_vector_store.py
from backend.rag.vector_store import VectorStore

print("🔍 测试向量库加载...")

try:
    # 加载向量库
    vs = VectorStore.load("vector_store.pkl")
    print(f"✅ 向量库加载成功！")
    print(f"📊 包含 {len(vs.docs)} 个文档块")
    
    # 测试第一个文档
    if vs.docs:
        print(f"\n📄 第一个文档示例:")
        print(f"   名称: {vs.docs[0]['name']}")
        print(f"   内容预览: {vs.docs[0]['text'][:100]}...")
    
    # 测试搜索功能（这会自动加载模型）
    print("\n🔎 测试搜索功能...")
    results = vs.search("考勤制度", top_k=2)
    print(f"✅ 搜索成功，找到 {len(results)} 个结果")
    for i, r in enumerate(results):
        print(f"   {i+1}. {r['name']} (相似度: {r['score']:.4f})")
    
    print("\n🎉 所有测试通过！")
    
except Exception as e:
    print(f"❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()