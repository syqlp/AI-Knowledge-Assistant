# test_full.py
print("="*50)
print("开始测试 SentenceTransformer")
print("="*50)

try:
    print("步骤1: 导入 SentenceTransformer...")
    from sentence_transformers import SentenceTransformer
    print("✅ 导入成功")
    
    print("\n步骤2: 加载模型 (shibing624/text2vec-base-chinese)...")
    print("这可能需要几秒钟时间下载模型...")
    model = SentenceTransformer("shibing624/text2vec-base-chinese")
    print("✅ 模型加载成功")
    
    print("\n步骤3: 测试文本编码...")
    test_text = "这是一段测试文本"
    embedding = model.encode(test_text)
    print(f"✅ 编码成功，向量维度: {len(embedding)}")
    
    print("\n🎉 所有测试通过！")
    
except Exception as e:
    print(f"\n❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()

print("="*50)