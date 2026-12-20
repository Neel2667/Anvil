"""A dependency-free TF-IDF retriever for local documents.

This is a small baseline useful for proving the retrieval workflow. For a real
corpus, benchmark a stronger embedding retriever and chunking strategy.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)
_TEXT_SUFFIXES = {".txt", ".md", ".rst", ".py", ".json", ".csv", ".html", ".yaml", ".yml"}


def terms(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


@dataclass(frozen=True)
class Document:
    text: str
    source: str = "unknown"


@dataclass(frozen=True)
class SearchResult:
    document: Document
    score: float


class TFIDFIndex:
    def __init__(self, documents: Iterable[Document] = ()) -> None:
        self.documents = list(documents)
        self._term_counts = [Counter(terms(document.text)) for document in self.documents]
        self._doc_freq: Counter[str] = Counter()
        for counts in self._term_counts:
            self._doc_freq.update(counts.keys())

    def add(self, text: str, source: str = "unknown") -> None:
        if not text.strip():
            return
        document = Document(text=text, source=source)
        self.documents.append(document)
        counts = Counter(terms(text))
        self._term_counts.append(counts)
        self._doc_freq.update(counts.keys())

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        query_counts = Counter(terms(query))
        if not query_counts or not self.documents:
            return []
        total_docs = len(self.documents)
        query_vector: dict[str, float] = {}
        for term, count in query_counts.items():
            idf = math.log(1.0 + (total_docs + 1) / (self._doc_freq.get(term, 0) + 1))
            query_vector[term] = (1.0 + math.log(count)) * idf
        query_norm = math.sqrt(sum(value * value for value in query_vector.values()))
        results: list[SearchResult] = []
        for document, counts in zip(self.documents, self._term_counts):
            if not counts:
                continue
            dot = 0.0
            doc_norm_sq = 0.0
            for term, count in counts.items():
                idf = math.log(1.0 + (total_docs + 1) / (self._doc_freq[term] + 1))
                weight = (1.0 + math.log(count)) * idf
                doc_norm_sq += weight * weight
                dot += weight * query_vector.get(term, 0.0)
            denom = query_norm * math.sqrt(doc_norm_sq)
            score = dot / denom if denom else 0.0
            if score > 0:
                results.append(SearchResult(document, score))
        results.sort(key=lambda result: (-result.score, result.document.source))
        return results[:top_k]

    def save(self, path: str | Path) -> None:
        payload = {"format": "anvil-tfidf-v1", "documents": [asdict(doc) for doc in self.documents]}
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TFIDFIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "anvil-tfidf-v1":
            raise ValueError("unsupported index format")
        return cls(Document(**doc) for doc in payload["documents"])


def chunk_text(text: str, *, chunk_chars: int = 1_200, overlap_chars: int = 160) -> list[str]:
    if chunk_chars < 1 or overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError("require chunk_chars > overlap_chars >= 0")
    cleaned = text.strip()
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_chars, len(cleaned))
        if end < len(cleaned):
            boundary = cleaned.rfind("\n", start + chunk_chars // 2, end)
            if boundary > start:
                end = boundary
        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap_chars)
    return [chunk for chunk in chunks if chunk]


def add_directory(index: TFIDFIndex, directory: str | Path, *, chunk_chars: int = 1_200) -> int:
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(root)
    added = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for index_in_file, chunk in enumerate(chunk_text(text, chunk_chars=chunk_chars)):
            index.add(chunk, source=f"{path}:{index_in_file + 1}")
            added += 1
    return added


def build_context(results: Iterable[SearchResult], *, max_chars: int = 5_000) -> str:
    sections: list[str] = []
    used = 0
    for result in results:
        section = f"[Source: {result.document.source}]\n{result.document.text.strip()}"
        remaining = max_chars - used
        if remaining <= 0:
            break
        if len(section) > remaining:
            section = section[:remaining]
        sections.append(section)
        used += len(section) + 2
    return "\n\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/search an Anvil TF-IDF document index.")
    parser.add_argument("--docs", required=True, help="directory of plain text / Markdown / source files")
    parser.add_argument("--index", default="anvil-index.json")
    parser.add_argument("--query", help="optional query to run after indexing")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    index = TFIDFIndex()
    count = add_directory(index, args.docs)
    index.save(args.index)
    print(f"indexed {count} chunks from {args.docs} into {args.index}")
    if args.query:
        for result in index.search(args.query, args.top_k):
            print(f"\n[{result.score:.3f}] {result.document.source}\n{result.document.text[:500]}")


if __name__ == "__main__":
    main()
