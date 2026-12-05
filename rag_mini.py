"""Miniature retrieval-augmented QA over a folder of text files.

Pipeline: split documents into sentence chunks, index the chunks with
TF-IDF, retrieve the best chunks for a question, and answer with the
single best-matching sentence from them — quoted verbatim, with its
source file. Extractive only: if nothing in the documents matches, the
answer is "not found", never an invention. Stdlib only.
"""
import math
import os
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
EXTENSIONS = (".txt", ".md")

# Removed before indexing/querying so that overlap on filler words
# alone ("what is the...") can never produce a fake match.
STOPWORDS = frozenset(
    "a an the is are was were be been of to in on at for with by and or "
    "what who when where why how does do did can could should would "
    "it its this that these those i you he she we they".split())


def tokenize(text):
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def split_sentences(text):
    text = " ".join(text.split())
    return [s.strip() for s in SENTENCE_RE.split(text) if s.strip()]


class RAG:
    def __init__(self, chunk_sentences=3):
        self.chunk_sentences = chunk_sentences
        self.chunks = []     # (source, chunk_text)
        self.vectors = []    # chunk tf-idf vector
        self.norms = []
        self.idf = {}

    # ---- indexing ---------------------------------------------------------
    @classmethod
    def from_folder(cls, folder, **kw):
        docs = []
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            if os.path.isfile(path) and name.lower().endswith(EXTENSIONS):
                with open(path, encoding="utf-8", errors="replace") as f:
                    docs.append((name, f.read()))
        return cls.from_documents(docs, **kw)

    @classmethod
    def from_documents(cls, docs, **kw):
        rag = cls(**kw)
        for name, text in docs:
            sentences = split_sentences(text)
            for i in range(0, len(sentences), rag.chunk_sentences):
                rag.chunks.append(
                    (name, " ".join(sentences[i:i + rag.chunk_sentences])))
        counts = [Counter(tokenize(text)) for _, text in rag.chunks]
        df = Counter()
        for c in counts:
            df.update(c.keys())
        n = len(counts)
        rag.idf = {t: math.log((1 + n) / (1 + d)) + 1.0
                   for t, d in df.items()}
        for c in counts:
            vec = {t: cnt * rag.idf[t] for t, cnt in c.items()}
            rag.vectors.append(vec)
            rag.norms.append(math.sqrt(sum(w * w for w in vec.values())))
        return rag

    # ---- retrieval ----------------------------------------------------------
    def _vector(self, text):
        c = Counter(t for t in tokenize(text) if t in self.idf)
        return {t: cnt * self.idf[t] for t, cnt in c.items()}

    @staticmethod
    def _cosine(qv, qnorm, vec, norm):
        if qnorm == 0.0 or norm == 0.0:
            return 0.0
        dot = sum(w * vec.get(t, 0.0) for t, w in qv.items())
        return dot / (qnorm * norm)

    def retrieve(self, question, k=3):
        """Top-k (source, chunk_text, score) for the question."""
        qv = self._vector(question)
        if not qv:
            return []
        qnorm = math.sqrt(sum(w * w for w in qv.values()))
        scored = []
        for i, (source, text) in enumerate(self.chunks):
            s = self._cosine(qv, qnorm, self.vectors[i], self.norms[i])
            if s > 0:
                scored.append((source, text, s))
        scored.sort(key=lambda p: (-p[2], p[0]))
        return scored[:k]

    def answer(self, question, k=3):
        """{'answer', 'source', 'score'} or None if nothing matches."""
        if not question or not question.strip():
            return None
        hits = self.retrieve(question, k)
        if not hits:
            return None
        qv = self._vector(question)
        qnorm = math.sqrt(sum(w * w for w in qv.values()))
        best = None
        for source, chunk, _ in hits:
            for sentence in split_sentences(chunk):
                sv = self._vector(sentence)
                snorm = math.sqrt(sum(w * w for w in sv.values()))
                s = self._cosine(qv, qnorm, sv, snorm)
                if s > 0 and (best is None or s > best["score"]):
                    best = {"answer": sentence, "source": source, "score": s}
        return best


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print('usage: rag_mini.py <folder> "<question>"')
        raise SystemExit(1)
    result = RAG.from_folder(sys.argv[1]).answer(sys.argv[2])
    if result is None:
        print("No answer found in the documents.")
    else:
        print(result["answer"])
        print(f"(source: {result['source']}, score: {result['score']:.3f})")
