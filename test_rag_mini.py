"""Tests for rag_mini. Run: python3 test_rag_mini.py"""
import os
import tempfile

from rag_mini import RAG, split_sentences

DOCS = [
    ("farm.txt",
     "The well pump draws 400 watts when it starts. The pump fills the "
     "pressure tank in about ten minutes. A solar array of six panels "
     "charges the battery bank during the day."),
    ("house.txt",
     "The wood stove heats the living room on cold nights. Winter nights "
     "in the valley can drop below freezing. The kitchen faucet drips "
     "slowly and needs a new washer."),
    ("animals.txt",
     "The barn cat keeps mice out of the feed room. Two dogs guard the "
     "goat pen at night. The hens lay about a dozen eggs a day."),
]


def main():
    rag = RAG.from_documents(DOCS)

    # the known answer sentence comes back, with the right source
    r = rag.answer("how many watts does the well pump draw?")
    assert r is not None
    assert r["answer"] == "The well pump draws 400 watts when it starts."
    assert r["source"] == "farm.txt"
    assert 0 < r["score"] <= 1.0

    r = rag.answer("what heats the living room?")
    assert r["answer"].startswith("The wood stove heats the living room")
    assert r["source"] == "house.txt"

    r = rag.answer("how many eggs do the hens lay?")
    assert "dozen eggs" in r["answer"] and r["source"] == "animals.txt"

    # the answer is always a verbatim sentence from the cited document
    texts = dict(DOCS)
    for q in ("solar panels battery", "dogs guard goat pen", "faucet drips"):
        r = rag.answer(q)
        assert r is not None and r["answer"] in texts[r["source"]], q

    # no matching content -> clean not-found, never an invented answer
    assert rag.answer("what is the capital of france?") is None
    assert rag.answer("how do i fix a carburetor?") is None
    assert rag.answer("zebra xylophone") is None

    # empty / filler-only questions are not-found, not errors
    assert rag.answer("") is None
    assert rag.answer("   ") is None
    assert rag.answer("what is the?") is None

    # retrieval: relevant chunk ranks first, scores descend
    hits = rag.retrieve("well pump watts", k=3)
    assert hits and hits[0][0] == "farm.txt"
    assert [h[2] for h in hits] == sorted((h[2] for h in hits), reverse=True)

    # chunking: 3 sentences per chunk, sentence splitter sanity
    assert len(split_sentences("One. Two! Three? Four")) == 4
    many = " ".join(f"Sentence number {i}." for i in range(7))
    chunked = RAG.from_documents([("many.txt", many)])
    assert len(chunked.chunks) == 3  # 3 + 3 + 1

    # folder loading works and agrees with from_documents
    with tempfile.TemporaryDirectory() as d:
        for name, text in DOCS:
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                f.write(text)
        frag = RAG.from_folder(d)
    assert frag.answer("how many watts does the well pump draw?")["source"] \
        == "farm.txt"

    # empty document set: everything is not-found, nothing crashes
    assert RAG.from_documents([]).answer("anything at all") is None
    assert RAG.from_documents([("e.txt", "")]).answer("pump") is None

    print("all tests passed")


if __name__ == "__main__":
    main()
