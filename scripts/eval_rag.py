"""문서 검색 평가: docs/corpus_qa.jsonl 의 질문으로 에이전틱 RAG 를 채점한다.

    python3 scripts/eval_rag.py                              # 오프라인 키워드 검색
    .venv-rag/bin/python scripts/eval_rag.py --tune          # AutoRAG 로 파이프라인을 고르고, 고른 것으로 다시 채점

채점: 답이 있는 질문은 정답 조각이 상위 k 개 안에 들고 status 가 ok 인지, 답이 없는 질문은 no_evidence 로 멈추는지.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weldsim.agent import KeywordRetriever, agentic_search  # noqa: E402

QA, CORPUS = ROOT / "docs" / "corpus_qa.jsonl", ROOT / "docs" / "corpus"


def load() -> tuple[KeywordRetriever, list[dict]]:
    """질문마다 gold = 정답 조각의 source 목록 (답이 없으면 빈 목록)."""
    r = KeywordRetriever.from_dir(CORPUS, ("*.md",))
    qa = [json.loads(x) for x in QA.read_text(encoding="utf-8").splitlines()]
    for x in qa:
        x["gold"] = [] if x["source"] is None else [s for s, text, _ in r.chunks if s.startswith(x["source"] + "#") and x["must"] in text]
        assert x["source"] is None or x["gold"], f"정답 조각이 코퍼스에 없음: {x}"
    return r, qa


def score(retriever, qa, k: int = 5) -> dict:
    wrong, hit, first, stop = [], 0, 0, 0
    for x in qa:
        res = agentic_search(retriever, x["q"], x["required"], top_k=k, force=True)
        got = [p.source for p in res.passages]
        if x["gold"]:
            ok = res.status == "ok" and any(s in got for s in x["gold"])
            hit += ok
            first += ok and got[0] in x["gold"]
        else:
            ok = res.status == "no_evidence"
            stop += ok
        if not ok:
            wrong.append({"q": x["q"], "gold": x["gold"], "status": res.status, "got": got, "missing": res.missing})
    n = sum(bool(x["gold"]) for x in qa)
    return {"n": n, f"recall@{k}": round(hit / n, 3), "first": round(first / n, 3),
            "n_unanswerable": len(qa) - n, "stopped": round(stop / max(len(qa) - n, 1), 3), "wrong": wrong}


def tune(r, qa, out: Path = ROOT / "logs" / "autorag") -> Path:
    """config/autorag.yaml 의 후보들을 같은 질문으로 비교해 가장 나은 파이프라인을 남긴다. 반환: trial 폴더."""
    import pandas as pd
    from autorag.evaluator import Evaluator
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    now = pd.Timestamp("2026-01-01")
    pd.DataFrame([{"doc_id": s, "contents": t, "metadata": {"last_modified_datetime": now, "prev_id": None, "next_id": None}}
                  for s, t, _ in r.chunks]).to_parquet(out / "corpus.parquet")
    pd.DataFrame([{"qid": f"q{i:03d}", "query": x["q"], "retrieval_gt": [x["gold"]], "generation_gt": [x["must"]]}
                  for i, x in enumerate(qa) if x["gold"]]).to_parquet(out / "qa.parquet")
    Evaluator(str(out / "qa.parquet"), str(out / "corpus.parquet"), project_dir=str(out / "project")).start_trial(
        str(ROOT / "config" / "autorag.yaml"))
    print(pd.read_csv(next((out / "project" / "0").glob("*/*/summary.csv"))).drop(columns=["filename"]).to_string(index=False))
    return out / "project" / "0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--tune", action="store_true")
    a = ap.parse_args()
    r, qa = load()
    if a.tune:
        from weldsim.agent import AutoRAGRetriever
        r = AutoRAGRetriever(tune(r, qa))
    res = score(r, qa, a.k)
    for w in res.pop("wrong"):
        print(json.dumps(w, ensure_ascii=False))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
