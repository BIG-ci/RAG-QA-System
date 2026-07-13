#!/usr/bin/env python
"""问答查询脚本 - 交互式问答"""
import yaml
from rag_pipeline import RAGPipeline


def main():
    with open('config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    rag = RAGPipeline(config)

    print("RAG问答系统已启动（输入 'quit' 退出）")
    print("-" * 50)

    while True:
        question = input("\n请输入问题: ").strip()
        if question.lower() in ['quit', 'exit', 'q']:
            print("再见！")
            break
        if not question:
            continue

        try:
            answer = rag.query(question)
            print(f"\n答案:\n{answer}")
            print("-" * 50)
        except Exception as e:
            print(f" 出错了: {e}")


if __name__ == "__main__":
    main()