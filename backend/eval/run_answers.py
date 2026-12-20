"""Generate real answers with the production LLM and grade them.

Run from backend/ (needs Qdrant and Ollama):  python eval/run_answers.py [ids...]

For each question in questions.json the engine answers exactly as the app does
(retrieval, rerank, row filter, qwen3 answer, groundedness check). The expected
facts are the source chunk(s) matched by the question's `must_contain`; the same
LLM then judges whether the answer is correct and complete against them. Also
reports how well the app's confidence label predicts correctness.
Results are saved after every question to answers_results.json.
"""
import asyncio
import json
import logging
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
logging.basicConfig(level=logging.WARNING)

from rag_engine_optimized import OptimizedRAGEngine  # noqa: E402
from run_eval import rank_of  # noqa: E402

COLLECTION = "it_kb_eval"
OUT = os.path.join(HERE, "answers_results.json")

JUDGE = """You are grading an answer from a question-answering system.

Question: {question}

Reference facts from the source document (the ground truth):
{reference}

Answer to grade:
{answer}

Grade the answer against the reference only:
- CORRECT: every fact the answer states about what was asked agrees with the reference (numbers, units and currencies must match exactly), and it gives the specific thing the question asks for.
- WRONG: it states a value or fact that contradicts the reference, gives the value for a different row/product/location/term, or does not answer the question.
Extra related detail is fine if it does not contradict the reference.

Reply with one line: CORRECT or WRONG, then a colon and a short reason."""


async def main():
    with open(os.path.join(HERE, "questions.json"), encoding="utf-8") as f:
        cases = json.load(f)
    only = {int(a) for a in sys.argv[1:]}
    if only:
        cases = [c for c in cases if c["id"] in only]

    engine = OptimizedRAGEngine(
        data_path=os.path.expanduser(os.getenv("SOURCE_DATA_DIR", "~/source-data")),
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        collection_name=COLLECTION,
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        llm_model=os.getenv("OLLAMA_LLM_MODEL", "qwen3:14b"),
        vision_model=os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:7b"),
        embedding_model=os.getenv("OLLAMA_EMBED_MODEL", "granite-embedding:278m"),
        chunk_size=int(os.getenv("CHUNK_SIZE", "384")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "48")),
        similarity_top_k=15, enable_hybrid=True, enable_reranking=True,
        bm25_top_k=10, rerank_top_n=10,
        rerank_model=os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
        check_model=os.getenv("OLLAMA_CHECK_MODEL", "granite3-guardian:2b"),
    )
    rows = []
    try:
        await engine.initialize()
        chunks = [(n.metadata.get("source_file", ""), n.get_content()) for n in engine.nodes]
        for case in cases:
            res = await engine.query(case["question"])
            answer = res["answer"]
            m = res["metrics"]
            ref = [t for s, t in chunks if case["source"] in s and all(x in t for x in case["must_contain"])]
            reference = "\n\n---\n\n".join(ref[:2])[:6000]
            verdict = str(engine.llm.complete(JUDGE.format(
                question=case["question"], reference=reference, answer=answer))).strip()
            verdict = re.sub(r"(?s)<think>.*?</think>", "", verdict).strip()
            row = {"id": case["id"], "kind": case["kind"], "question": case["question"],
                   "answer": answer, "verdict": verdict, "correct": verdict.upper().startswith("CORRECT"),
                   "confidence": m.get("confidence"), "grounded": m.get("grounded"),
                   "relevance": m.get("relevance_score")}
            rows.append(row)
            print(f"Q{row['id']:<3}{'OK ' if row['correct'] else 'BAD'} conf={row['confidence']:<9} {verdict[:110]}", flush=True)
            with open(OUT, "w", encoding="utf-8") as f:
                json.dump(rows, f, indent=1)
    finally:
        if getattr(engine, "client", None):
            engine.client.delete_collection(COLLECTION)

    n = len(rows)
    print(f"\nCorrect: {sum(r['correct'] for r in rows)}/{n}")
    for kind in dict.fromkeys(r["kind"] for r in rows):
        s = [r for r in rows if r["kind"] == kind]
        print(f"  {kind:<9}{sum(r['correct'] for r in s)}/{len(s)}")
    print("\nConfidence label vs correctness:")
    for conf in ("high", "medium", "low", "unchecked"):
        s = [r for r in rows if r["confidence"] == conf]
        if s:
            print(f"  {conf:<10}{len(s):>3} answers, {sum(r['correct'] for r in s)} correct")


if __name__ == "__main__":
    asyncio.run(main())
