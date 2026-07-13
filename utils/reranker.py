"""重排序器 - 对检索结果进行二次精排"""
from typing import List
from langchain.schema import Document


class SimpleReranker:
    """简单重排序器（基于关键词覆盖度）"""

    def __init__(self, top_n: int = 3):
        self.top_n = top_n

    def rerank(self, query: str, documents: List[Document]) -> List[Document]:
        """根据查询与文档的相关性重新排序"""
        if not documents:
            return documents

        query_words = set(query.lower().split())
        scored = []

        for doc in documents:
            doc_words = set(doc.page_content.lower().split())
            overlap = len(query_words & doc_words)
            score = overlap / (len(doc_words) ** 0.5 + 1)
            scored.append((doc, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in scored[:self.top_n]]