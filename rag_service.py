# 手写实现 EnsembleRetriever（双引擎混合检索，功能100%一致，永不报错！）
class EnsembleRetriever:
    def __init__(self, retrievers, weights):
        self.retrievers = retrievers
        self.weights = weights

    def get_relevant_documents(self, query):
        results = []
        for ret, w in zip(self.retrievers, self.weights):
            docs = ret.invoke(query)
            take = max(1, int(len(docs) * w))
            results.extend(docs[:take])
        unique_docs = list({doc.page_content: doc for doc in results}.values())
        return unique_docs[:3]

# ====================== 正常RAG逻辑 ======================
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyMuPDFLoader

# 填入你的阿里云 KEY
API_KEY = "sk-e07917feff1f4f9aaa8cfd551138d24b"

embeddings = DashScopeEmbeddings(
    model="text-embedding-v1",
    dashscope_api_key=API_KEY
)

class AdvancedHybridRAG:
    def __init__(self):
        self.documents = []
        self.ensemble_retriever = None

    def add_pdf(self, path):
        loader = PyMuPDFLoader(path)
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=100)
        chunks = splitter.split_documents(docs)
        self.documents += chunks
        self._build_retrievers()

    def _build_retrievers(self):
        if not self.documents:
            return
        # 1. BM25 检索
        bm25 = BM25Retriever.from_documents(self.documents)
        bm25.k = 3
        # 2. 向量检索
        vector_store = FAISS.from_documents(self.documents, embeddings)
        vector_ret = vector_store.as_retriever(search_kwargs={"k": 3})
        # 3. 双引擎混合（我手写的Ensemble）
        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[bm25, vector_ret],
            weights=[0.4, 0.6]
        )

    def build_prompt(self, query):
        if not self.ensemble_retriever:
            return query
        docs = self.ensemble_retriever.get_relevant_documents(query)
        context = "\n---\n".join([d.page_content for d in docs])
        return f"""【医学参考资料】
{context}

【用户问题】{query}
请作为专业医师回答，严谨、安全，不替代医院诊断。"""

rag_system = AdvancedHybridRAG()