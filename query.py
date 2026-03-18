# query.py
#!/usr/bin/env python
# -*- coding: utf-8 -*-

from backend.rag.vector_store import VectorStore
import sys

def print_colored(text, color='white'):
    """彩色输出"""
    colors = {
        'red': '\033[91m',
        'green': '\033[92m',
        'yellow': '\033[93m',
        'blue': '\033[94m',
        'purple': '\033[95m',
        'cyan': '\033[96m',
        'white': '\033[0m'
    }
    print(f"{colors.get(color, colors['white'])}{text}\033[0m")

def main():
    # 加载向量库
    print_colored("📚 加载向量库...", 'yellow')
    vs = VectorStore.load("vector_store.pkl")
    print_colored(f"✅ 加载成功！共 {len(vs.docs)} 个文档", 'green')
    
    # 如果是直接查询模式
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        print_colored(f"\n🔍 查询: {query}", 'cyan')
        results = vs.search(query, top_k=3)
        
        for i, r in enumerate(results, 1):
            print_colored(f"\n--- 结果 {i} ---", 'cyan')
            print_colored(f"📄 {r['name']}", 'blue')
            print_colored(f"📊 相似度: {r['score']:.4f}", 'yellow')
            print_colored(f"📝 内容:", 'purple')
            print(r['text'])
        return
    
    # 交互式模式
    print_colored("\n💡 输入问题开始查询 (输入 'quit' 退出)", 'yellow')
    print_colored("-" * 50, 'cyan')
    
    while True:
        try:
            query = input("\n❓ 问题: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print_colored("👋 再见！", 'purple')
                break
            
            if not query:
                continue
            
            print_colored("🔍 搜索中...", 'yellow')
            results = vs.search(query, top_k=3)
            
            if not results:
                print_colored("❌ 未找到相关结果", 'red')
                continue
            
            print_colored(f"\n📊 找到 {len(results)} 个相关结果:", 'green')
            
            for i, r in enumerate(results, 1):
                print_colored(f"\n--- 结果 {i} ---", 'cyan')
                print_colored(f"📄 {r['name']}", 'blue')
                print_colored(f"📊 相似度: {r['score']:.4f}", 'yellow')
                print_colored(f"📝 内容:", 'purple')
                print(r['text'])
                
        except KeyboardInterrupt:
            print_colored("\n\n👋 再见！", 'purple')
            break
        except Exception as e:
            print_colored(f"❌ 错误: {e}", 'red')

if __name__ == "__main__":
    main()