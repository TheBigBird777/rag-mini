# rag-mini

Miniature retrieval-augmented question answering over a folder of text
files, in one stdlib-only Python file. It answers by **quoting a real
sentence from your documents and citing its source** — and when nothing
in the documents matches, it says so instead of making something up.

## Usage

```
$ python3 rag_mini.py ./notes "how many watts does the well pump draw?"
The well pump draws 400 watts when it starts.
(source: farm.txt, score: 0.707)

$ python3 rag_mini.py ./notes "what is the capital of france?"
No answer found in the documents.
```

As a library:

```python
from rag_mini import RAG

rag = RAG.from_folder("./notes")
hit = rag.answer("how many watts does the well pump draw?")
hit["answer"]  # 'The well pump draws 400 watts when it starts.'
hit["source"]  # 'farm.txt'
rag.answer("how do i fix a carburetor?")  # None — not in the documents
```

How it works: documents are split into chunks of 3 sentences, indexed
with TF-IDF (a small stopword list is removed first, so overlap on
filler words like "what is the" can never fake a match). The top
chunks for the question are retrieved by cosine similarity, and the
answer is the single best-matching sentence inside them.

## Tests

```
python3 test_rag_mini.py
```

Covers: known answer sentences returned verbatim with the correct
source for three questions, answers always being real sentences from
the cited file, clean not-found for off-topic questions, empty and
filler-only questions, retrieval ordering, chunking, folder loading,
and empty document sets.

## Limits

- Extractive only: it can quote your documents, never summarize,
  combine facts across sentences, or do arithmetic on them. Questions
  whose answers are spread over several sentences will miss.
- Keyword retrieval (TF-IDF): no synonyms and no stemming — "draw"
  doesn't match "draws" unless both appear near the real keywords.
  Semantic retrieval needs embeddings.
- One global score threshold of "any overlap at all": a question with
  a single weak keyword in common will quote that sentence. Honest,
  cited, and easy to eyeball — but check the citation.
- Index is rebuilt from disk per run and held in memory.

## Support

If this project saved you time, you can support its development on Ko-fi: https://ko-fi.com/shirebound
