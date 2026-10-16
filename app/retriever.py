import gc
import pickle
import re
import time
from pathlib import Path

from fastembed import TextEmbedding
from flashrank import Ranker, RerankRequest
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

DATA_DIR = Path("data")
INDEX_DIR = Path("faiss_index")

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "ms-marco-TinyBERT-L-2-v2"


class FastEmbedWrapper(Embeddings):
    """Lightweight ONNX Runtime embeddings wrapper for LangChain FAISS (zero PyTorch)."""

    def __init__(self, model_name: str = EMBED_MODEL):
        self.model = TextEmbedding(model_name=model_name, threads=1)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self.model.embed(texts, batch_size=32)]

    def embed_query(self, text: str) -> list[float]:
        return next(self.model.embed([text])).tolist()


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 keyword matching."""
    return re.findall(r"\w+", text.lower())


def rrf_merge(
    dense_docs: list[Document],
    sparse_docs: list[Document],
    k: int = 60,
) -> list[Document]:
    """Reciprocal Rank Fusion: score = sum(1 / (k + rank)) across retrievers."""
    scores: dict[int, float] = {}
    doc_map: dict[int, Document] = {}

    for ranked_list in (dense_docs, sparse_docs):
        for rank, doc in enumerate(ranked_list, start=1):
            cid = doc.metadata["chunk_id"]
            doc_map[cid] = doc
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)

    sorted_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [doc_map[cid] for cid in sorted_ids]


class HybridRetriever:
    """
    Two-stage hybrid search (ONNX Runtime — low memory):
      Stage 1 (Recall):    FAISS semantic search + BM25 keyword search -> merged via RRF
      Stage 2 (Precision): FlashRank ONNX Cross-Encoder re-ranks the top candidates
    """

    def __init__(self, data_dir: Path = DATA_DIR, index_dir: Path = INDEX_DIR):
        self.data_dir = data_dir
        self.index_dir = index_dir
        self.chunks_file = index_dir / "chunks.pkl"

        self.embeddings = FastEmbedWrapper(EMBED_MODEL)
        self.reranker = Ranker(model_name=RERANK_MODEL)

        self.vectorstore: FAISS | None = None
        self.chunks: list[Document] = []
        self.bm25: BM25Okapi | None = None

        self._load_or_build_index()
        gc.collect()

    def _load_or_build_index(self) -> None:
        if (self.index_dir / "index.faiss").exists() and self.chunks_file.exists():
            self.vectorstore = FAISS.load_local(
                str(self.index_dir),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            with open(self.chunks_file, "rb") as f:
                self.chunks = pickle.load(f)
        else:
            self._build_and_save_index()

        tokenized_corpus = [_tokenize(doc.page_content) for doc in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _build_and_save_index(self) -> None:
        self.chunks = self._ingest_pdfs()
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.vectorstore = FAISS.from_documents(self.chunks, self.embeddings)
        self.vectorstore.save_local(str(self.index_dir))
        with open(self.chunks_file, "wb") as f:
            pickle.dump(self.chunks, f)

    def rebuild_index(self) -> int:
        """Re-ingest all PDFs in data_dir and refresh FAISS + BM25 in memory."""
        self._build_and_save_index()
        tokenized_corpus = [_tokenize(doc.page_content) for doc in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        gc.collect()
        return len(self.chunks)

    def add_pdf(self, pdf_path: Path) -> int:
        """Incrementally index a single new PDF without re-embedding existing files."""
        raw_docs = PyPDFLoader(str(pdf_path)).load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=80,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        new_chunks = splitter.split_documents(raw_docs)
        if not new_chunks:
            raise ValueError("No extractable text found in PDF (scanned image PDFs are not supported).")

        start_id = len(self.chunks)
        for offset, doc in enumerate(new_chunks):
            doc.metadata["chunk_id"] = start_id + offset

        self.vectorstore.add_documents(new_chunks)
        self.chunks.extend(new_chunks)

        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.vectorstore.save_local(str(self.index_dir))
        with open(self.chunks_file, "wb") as f:
            pickle.dump(self.chunks, f)

        tokenized_corpus = [_tokenize(doc.page_content) for doc in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        gc.collect()
        return len(self.chunks)

    def list_documents(self) -> list[str]:
        if not self.data_dir.exists():
            return []
        return [p.name for p in sorted(self.data_dir.glob("*.pdf"))]

    def _ingest_pdfs(self) -> list[Document]:
        pdf_files = sorted(self.data_dir.glob("*.pdf"))
        if not pdf_files:
            raise FileNotFoundError(
                f"No PDF files found in '{self.data_dir}'. Drop 1-2 PDFs there first."
            )

        raw_docs: list[Document] = []
        for pdf in pdf_files:
            raw_docs.extend(PyPDFLoader(str(pdf)).load())

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=80,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(raw_docs)

        for idx, doc in enumerate(chunks):
            doc.metadata["chunk_id"] = idx
        return chunks

    def retrieve(
        self,
        query: str,
        recall_k: int = 15,
        rerank_pool: int = 12,
        top_k: int = 5,
    ) -> list[tuple[Document, float]]:
        """Returns top_k (Document, cross_encoder_score) pairs."""
        dense_docs = self.vectorstore.similarity_search(query, k=recall_k)

        bm25_scores = self.bm25.get_scores(_tokenize(query))
        top_sparse_idx = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )[:recall_k]
        sparse_docs = [self.chunks[i] for i in top_sparse_idx]

        candidates = rrf_merge(dense_docs, sparse_docs)[:rerank_pool]

        passages = [
            {"id": idx, "text": doc.page_content}
            for idx, doc in enumerate(candidates)
        ]
        ranked = self.reranker.rerank(RerankRequest(query=query, passages=passages))
        return [(candidates[item["id"]], float(item["score"])) for item in ranked[:top_k]]