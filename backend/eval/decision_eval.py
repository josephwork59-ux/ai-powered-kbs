"""Compare decision models with the current answer check and reranker.

Run from backend/ (needs Ollama 0.40+):

  python eval/decision_eval.py check  cases.json out.json MODEL [MODEL ...]
  python eval/decision_eval.py rerank pools.json out.json MODEL [MODEL ...]

check:  cases.json is [{id, variant, question, context, answer, grounded}].
        A model name containing "guardian" is run the way the app runs it;
        any other name is asked through Ollama's decision API.
rerank: pools.json is a list of eval questions, each with "pool": [[source, text]].
        MODEL may also be a Hugging Face cross-encoder (contains "reranker").
"""
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request

OLLAMA = "http://localhost:11434"

GROUNDED = {
    "type": "noul",
    "instructions": "Every claim and value in the answer is supported by the excerpts.",
    "criteria": {
        "true": "The excerpts state everything the answer says, for the item the question asks about.",
        "false": "The answer states a value, name or claim that the excerpts do not support.",
    },
}
RELEVANT = {
    "type": "noul",
    "instructions": "The excerpt contains the information needed to answer the question.",
}


def post(path, body, timeout=900):
    request = urllib.request.Request(OLLAMA + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"{error.code}: {error.read().decode()[:200]}") from None


def decide(model, state, question):
    """The model's probability that the statement in `question` is true."""
    reply = post("/v1/systemone", {"model": model, "state": state,
                                   "questions": {"q": question}, "keep_alive": "30m"})
    return reply["answers"]["q"]["noul"], reply["usage"]["input_tokens"]


def guardian(model, context, answer):
    """The app's own answer check, plus the probability behind its Yes/No."""
    reply = post("/api/chat", {
        "model": model,
        "messages": [{"role": "system", "content": "groundedness"},
                     {"role": "context", "content": context},
                     {"role": "assistant", "content": answer}],
        "options": {"num_ctx": 8192, "num_predict": 5, "temperature": 0},
        "stream": False, "logprobs": True, "top_logprobs": 10, "keep_alive": "30m",
    })
    verdict = reply["message"]["content"].strip().lower()
    mass = {"yes": 0.0, "no": 0.0}  # "yes" means NOT grounded
    for step in reply.get("logprobs") or []:
        for alternative in step.get("top_logprobs") or []:
            word = alternative["token"].strip().lower()
            if word in mass:
                mass[word] += math.exp(alternative["logprob"])
        if step["token"].strip().lower() in mass:
            break
        mass = {"yes": 0.0, "no": 0.0}
    total = mass["yes"] + mass["no"]
    if total:
        p = mass["no"] / total
    else:
        p = 0.0 if verdict.startswith("yes") else 1.0
    return p, reply.get("prompt_eval_count")


def auroc(rows):
    good = [r["p"] for r in rows if r["grounded"]]
    bad = [r["p"] for r in rows if not r["grounded"]]
    if not good or not bad:
        return None
    return sum((g > b) + 0.5 * (g == b) for g in good for b in bad) / (len(good) * len(bad))


def scores(rows):
    """Accuracy, calibration and speed of grounded-probabilities against labels."""
    n = len(rows)
    right = [(r["p"] >= 0.5) == r["grounded"] for r in rows]
    by_class = [[ok for ok, r in zip(right, rows) if r["grounded"] is label] for label in (True, False)]
    ece = 0.0
    for low in range(5):  # five bins: the set is small
        members = [(r, ok) for r, ok in zip(rows, right)
                   if low == min(int((max(r["p"], 1 - r["p"]) - 0.5) * 10), 4)]
        if members:
            confidence = statistics.mean(max(r["p"], 1 - r["p"]) for r, _ in members)
            ece += len(members) / n * abs(confidence - statistics.mean(ok for _, ok in members))
    return {
        "n": n,
        "accuracy": sum(right) / n,
        "balanced_accuracy": statistics.mean(sum(c) / len(c) for c in by_class if c),
        "caught_bad": sum(by_class[1]) / len(by_class[1]) if by_class[1] else None,
        "kept_good": sum(by_class[0]) / len(by_class[0]) if by_class[0] else None,
        "auroc": auroc(rows),
        "brier": statistics.mean((r["p"] - r["grounded"]) ** 2 for r in rows),
        "ece": ece,
        "median_s": statistics.median(r["seconds"] for r in rows),
    }


def run_check(cases, model):
    is_guardian = "guardian" in model
    ask = (lambda c: guardian(model, c["context"], c["answer"])) if is_guardian else (
        lambda c: decide(model, {"excerpts": c["context"], "question": c["question"],
                                 "answer": c["answer"]}, GROUNDED))
    ask({**cases[0], "context": "warm up", "answer": "warm up"})  # load the model untimed
    rows, failures = [], []
    for case in cases:
        start = time.time()
        try:
            p, tokens = ask(case)
        except Exception as error:
            failures.append({"id": case["id"], "variant": case["variant"], "error": str(error)})
            continue
        rows.append({"id": case["id"], "variant": case["variant"], "grounded": case["grounded"],
                     "p": p, "tokens": tokens, "seconds": time.time() - start})
        print(f"  {model} Q{case['id']} {case['variant']:<9} label={case['grounded']!s:<5} "
              f"p={p:.3f} {rows[-1]['seconds']:.1f}s", flush=True)
    return {"summary": scores(rows) if rows else None, "failures": failures, "rows": rows}


def rank_of(case, chunks):
    for rank, (source, text) in enumerate(chunks, 1):
        if case["source"] in source and all(s in text for s in case["must_contain"]):
            return rank
    return None


def run_rerank(cases, model):
    if "reranker" in model:
        from sentence_transformers import CrossEncoder
        encoder = CrossEncoder(model, max_length=512)
        score = lambda q, texts: list(encoder.predict([(q, t) for t in texts]))
    else:
        score = lambda q, texts: [decide(model, {"question": q, "excerpt": t}, RELEVANT)[0] for t in texts]
    score("warm up", ["warm up"])
    rows = []
    for case in cases:
        start = time.time()
        values = score(case["question"], [text for _, text in case["pool"]])
        seconds = time.time() - start
        ordered = [chunk for _, chunk in sorted(zip(values, case["pool"]), key=lambda x: -x[0])]
        rows.append({"id": case["id"], "rank": rank_of(case, ordered), "seconds": seconds,
                     "chunks": len(ordered)})
        print(f"  {model} Q{case['id']} rank={rows[-1]['rank']} {seconds:.1f}s", flush=True)
    ranks = [r["rank"] for r in rows]
    n = len(ranks)
    return {"summary": {
        "n": n,
        "hit@1": sum(1 for x in ranks if x == 1) / n,
        "hit@5": sum(1 for x in ranks if x and x <= 5) / n,
        "mrr": sum(1 / x for x in ranks if x) / n,
        "median_s": statistics.median(r["seconds"] for r in rows),
    }, "rows": rows}


def main():
    mode, cases_path, out_path, *models = sys.argv[1:]
    with open(cases_path, encoding="utf-8") as f:
        cases = json.load(f)
    run = {"check": run_check, "rerank": run_rerank}[mode]
    results = {}
    for model in models:
        try:
            results[model] = run(cases, model)
        except Exception as error:
            results[model] = {"summary": None, "error": str(error)}
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1)
        print(model, json.dumps(results[model].get("summary") or results[model].get("error")), flush=True)


if __name__ == "__main__":
    main()
