"""Measure retrieval quality at each stage of the hybrid pipeline.

Run from backend/ (needs Qdrant and Ollama):  python eval/run_eval.py

A retrieved chunk counts as correct when it comes from the expected source file
and contains every `must_contain` string, so results stay comparable after the
chunk size or tokenizer changes. No answers are generated or judged.
"""
import asyncio
import json
import logging
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
logging.basicConfig(level=logging.WARNING)

from rag_engine_optimized import OptimizedRAGEngine  # noqa: E402

COLLECTION = "it_kb_eval"  # separate from the running app's collection


class PromptRecorder:
    """Stands in for the LLM so query() runs end to end without generating."""

    prompt = ""

    def complete(self, prompt):
        self.prompt = prompt
        return ""


def from_nodes(results):
    return [(r.node.metadata.get("source_file", ""), r.node.get_content()) for r in results]


def from_prompt(prompt):
    """The chunks the app would actually hand to the LLM, in order."""
    context = prompt.split("Knowledge base excerpts:\n", 1)[1].rsplit("\n\nQuestion:", 1)[0]
    chunks = []
    for block in context.split("\n---\n[Source "):
        head, content = block.split("\nContent: ", 1)
        source = head.split("\nFile: ", 1)[1].split("\n", 1)[0]
        chunks.append((source, content))
    return chunks


def rank_of(case, chunks):
    for rank, (source, text) in enumerate(chunks, 1):
        if case["source"] in source and all(s in text for s in case["must_contain"]):
            return rank
    return None


async def main():
    with open(os.path.join(HERE, "questions.json"), encoding="utf-8") as f:
        cases = json.load(f)

    # Same settings as main.py
    engine = OptimizedRAGEngine(
        data_path=os.path.expanduser(os.getenv("SOURCE_DATA_DIR", "~/source-data")),
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        collection_name=COLLECTION,
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        llm_model=os.getenv("OLLAMA_LLM_MODEL", "gemma4:26b"),
        vision_model=os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:7b"),
        embedding_model=os.getenv("OLLAMA_EMBED_MODEL", "granite-embedding:278m"),
        chunk_size=int(os.getenv("CHUNK_SIZE", "384")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "48")),
        similarity_top_k=15,
        enable_hybrid=True,
        enable_reranking=True,
        bm25_top_k=10,
        rerank_top_n=10,
        rerank_model=os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
    )
    try:
        await engine.initialize()
        if engine.pending_images:
            print(f"WARNING: {len(engine.pending_images)} image(s) not cached, so not searchable here")

        # A question nothing in the index can answer is a broken test, not a miss
        everything = from_nodes([type("R", (), {"node": n}) for n in engine.nodes])
        broken = [c["id"] for c in cases if rank_of(c, everything) is None]
        if broken:
            sys.exit(f"No chunk satisfies question(s) {broken}; fix questions.json")

        engine.llm = recorder = PromptRecorder()
        retriever = engine.index.as_retriever(similarity_top_k=engine.similarity_top_k)

        rows = []
        for case in cases:
            question = case["question"]
            dense = retriever.retrieve(question)
            bm25 = engine._bm25_search(question, engine.bm25_top_k)
            seen = {r.node.node_id for r in dense}
            pool = dense + [r for r in bm25 if r.node.node_id not in seen]
            await engine.query(question)
            stages = {
                "dense": from_nodes(dense),
                "bm25": from_nodes(bm25),
                "pool": from_nodes(pool),
                "final": from_prompt(recorder.prompt),
            }
            rows.append({**case, "ranks": {k: rank_of(case, v) for k, v in stages.items()},
                         "sizes": {k: len(v) for k, v in stages.items()}})
    finally:
        if getattr(engine, "client", None):
            engine.client.delete_collection(COLLECTION)

    def summary(subset, stage):
        ranks = [r["ranks"][stage] for r in subset]
        n = len(ranks)
        hit = lambda k: sum(1 for x in ranks if x and x <= k) / n
        mrr = sum(1 / x for x in ranks if x) / n
        return hit(1), hit(5), hit(10**9), mrr

    print(f"\n{len(rows)} questions, {len(engine.nodes)} chunks")
    print(f"{'stage':<8}{'hit@1':>8}{'hit@5':>8}{'found':>8}{'MRR':>8}")
    for stage in ("dense", "bm25", "pool", "final"):
        h1, h5, found, mrr = summary(rows, stage)
        # The pool is unordered (dense then BM25), so only "found" means anything
        cells = f"{'-':>8}{'-':>8}{found:>8.0%}{'-':>8}" if stage == "pool" else \
                f"{h1:>8.0%}{h5:>8.0%}{found:>8.0%}{mrr:>8.2f}"
        print(f"{stage:<8}{cells}")

    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
    print(f"\nFound in the final context, by question type:")
    for kind, subset in by_kind.items():
        print(f"  {kind:<9}{sum(1 for r in subset if r['ranks']['final'])}/{len(subset)}")

    print("\nNot ranked first in the final context (rank; - = missing):")
    for r in rows:
        k = r["ranks"]
        if k["final"] != 1:
            ranks = "  ".join(f"{s}={k[s] or '-'}" for s in ("dense", "bm25", "pool", "final"))
            print(f"  Q{r['id']:<3}{ranks:<40} {r['question'][:70]}")

    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    asyncio.run(main())
