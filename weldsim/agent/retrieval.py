"""문서 검색과 에이전틱 RAG 정책.

두 단계로 쓴다.
  1) 오프라인 튜닝: Markr AutoRAG 로 용접 문서 코퍼스 + 평가 질문(QA)에 맞는 최적 파이프라인을 찾는다.
     (qa.parquet, corpus.parquet → Evaluator → trial 폴더)  이 파일은 그 결과를 '쓰는' 쪽이다.
  2) 실행 중: 에이전트가 search_docs 도구를 부르면 agentic_search 가
     - 검색이 필요한 요청인지 판단하고
     - 결과가 요청 조건(재질·자세·두께 등)을 담고 있는지 확인하고
     - 부족하면 검색어를 바꿔 다시 찾고
     - 끝내 없으면 '근거 없음'을 돌려준다 (추측 금지).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass
class Passage:
    text: str
    source: str            # 파일명, 문서 ID, 조항 번호 등 — 기록에 그대로 남긴다
    score: float = 0.0


class Retriever(Protocol):
    def search(self, query: str, top_k: int = 5) -> list[Passage]:
        ...


# --------------------------------------------------------------------------- 오프라인 검색
_TOKEN = re.compile(r"[0-9]+(?:\.[0-9]+)?%?|[A-Za-z]+|[가-힣]+")


def _tokens(s: str) -> list[str]:
    toks = [t.lower() for t in _TOKEN.findall(s)]
    # 한글은 2글자 조각도 추가 (조사 붙은 말 대응: '예열온도는' → '예열', '열온', ...)
    extra = []
    for t in toks:
        if re.fullmatch(r"[가-힣]{3,}", t):
            extra += [t[i:i + 2] for i in range(len(t) - 1)]
    return toks + extra


class KeywordRetriever:
    """의존성 없는 BM25 근사. 개발·테스트용 (AutoRAG 파이프라인이 준비되기 전).

    docs: {source: text}. 긴 문서는 빈 줄 기준으로 조각내고, 조각마다 문서 제목('# ' 줄)을 붙여 혼자서도 뜻이 통하게 한다.
    """

    def __init__(self, docs: dict[str, str], k1: float = 1.4, b: float = 0.75):
        self.chunks: list[tuple[str, str, list[str]]] = []
        for src, text in docs.items():
            parts = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
            title = parts.pop(0) if len(parts) > 1 and parts[0].startswith("# ") and "\n" not in parts[0] else ""
            for i, part in enumerate(parts):
                part = f"{title}\n{part}" if title else part
                self.chunks.append((f"{src}#{i}", part, _tokens(part)))
        self.k1, self.b = k1, b
        n = len(self.chunks)
        self.avgdl = sum(len(c[2]) for c in self.chunks) / max(n, 1)
        df: dict[str, int] = {}
        for _, _, toks in self.chunks:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    @classmethod
    def from_dir(cls, path: str | Path, patterns=("*.md", "*.txt", "*.json", "*.jsonl")):
        docs = {}
        for pat in patterns:
            for p in Path(path).rglob(pat):
                docs[p.name] = p.read_text(encoding="utf-8", errors="ignore")
        return cls(docs)

    def search(self, query: str, top_k: int = 5) -> list[Passage]:
        q = _tokens(query)
        out = []
        for src, text, toks in self.chunks:
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf.get(t, 0) * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * len(toks) / self.avgdl))
            if s > 0:
                out.append(Passage(text, src, s))
        out.sort(key=lambda p: -p.score)
        return out[:top_k]


class AutoRAGRetriever:
    """Markr AutoRAG(0.3.28 에서 확인)로 찾은 최적 파이프라인을 쓴다. 튜닝은 scripts/eval_rag.py --tune.

    두 가지 방식 중 하나:
      - trial_folder: 같은 프로세스에서 실행 (AutoRAG 가 설치된 .venv-rag 파이썬에서)
      - api_url: `autorag run_api --trial_dir <trial>` 로 띄운 서버 주소 (예: http://127.0.0.1:8000). AutoRAG 없는 파이썬에서도 쓴다
    """

    def __init__(self, trial_folder: str | Path | None = None, api_url: str | None = None):
        if not (trial_folder or api_url):
            raise ValueError("trial_folder 또는 api_url 중 하나가 필요")
        self.api_url = api_url
        self.runner = None
        if trial_folder:
            from autorag.deploy import Runner
            self.runner = Runner.from_trial_folder(str(trial_folder))

    def search(self, query: str, top_k: int = 5) -> list[Passage]:
        if self.runner is not None:
            rows = self._run(query, top_k)
        else:
            import urllib.request
            req = urllib.request.Request(self.api_url.rstrip("/") + "/v1/retrieve", data=json.dumps({"query": query}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                rows = [(p["content"], p["doc_id"], p["score"]) for p in json.loads(r.read().decode())["passages"]]
        return [Passage(str(t), str(i), float(s)) for t, i, s in rows][:top_k]

    def _run(self, query: str, top_k: int) -> list[tuple]:
        """Runner.run 은 결과 열 하나만 돌려줘서 본문·번호·점수를 함께 얻으려고 모듈을 직접 차례로 부른다."""
        import pandas as pd
        df = pd.DataFrame({"qid": ["q"], "query": [query], "retrieval_gt": [[]], "generation_gt": [""]})
        for module, param in zip(self.runner.module_instances, self.runner.module_params):
            new = module.pure(previous_result=df, **{**param, **({"top_k": top_k} if "top_k" in param else {})})
            df = pd.concat([df.drop(columns=df.columns.intersection(new.columns)), new], axis=1)
        row = df.iloc[0]
        end = next(e for e in ("", "_semantic", "_lexical") if f"retrieved_ids{e}" in row)         # 검색 노드 종류에 따라 열 이름이 다르다
        return list(zip(row[f"retrieved_contents{end}"], row[f"retrieved_ids{end}"], row[f"retrieve_scores{end}"]))


# --------------------------------------------------------------------------- 에이전틱 RAG 정책
@dataclass
class RetrievalPolicy:
    """검색 여부 판단 규칙. 용접은 근거가 생명이라 '애매하면 검색'이 기본."""

    always_terms: tuple = ("wps", "pqr", "예열", "입열", "층간", "전류", "전압", "속도", "합격",
                           "불합격", "허용", "규격", "기준", "두께", "재질", "자세", "결함",
                           "기공", "언더컷", "균열", "용입", "비파괴", "ni", "sm490", "1g", "2g",
                           "3g", "4g", "5g", "6g")
    skip_patterns: tuple = (r"^(다음|계속|진행|시작|멈춰|정지|중지|재개)(해|하자|해줘)?[.!]?$",
                            r"^(ok|okay|ㅇㅇ|응|네)$")
    max_rounds: int = 3
    min_score: float = 0.5

    def should_retrieve(self, message: str) -> bool:
        m = message.strip().lower()
        if any(re.match(p, m) for p in self.skip_patterns):
            return False
        return any(t in m for t in self.always_terms) or len(m) > 12


@dataclass
class SearchResult:
    status: str                         # "ok" | "no_evidence" | "skipped"
    passages: list[Passage] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        out = {"status": self.status, "queries": self.queries, "missing": self.missing}
        if self.status == "no_evidence":                   # 본문을 주면 LLM 이 그걸로 추측한다. 어디까지 봤는지만 알린다
            return {**out, "message": "조건에 맞는 근거가 없음 — 추측하지 말고 사람에게 물을 것", "closest": [p.source for p in self.passages]}
        return {**out, "passages": [{"source": p.source, "score": round(p.score, 3), "text": p.text} for p in self.passages]}


def _missing(p: Passage, required: list[str]) -> list[str]:
    """이 조각에 없는 조건 ('9% Ni' = '9%Ni')."""
    flat = lambda t: re.sub(r"\s", "", t.lower())                                        # noqa: E731
    return [r for r in required if flat(r) not in flat(p.text)]


def agentic_search(retriever: Retriever, query: str, required: list[str] | None = None,
                   policy: RetrievalPolicy | None = None, top_k: int = 5,
                   force: bool = False) -> SearchResult:
    """검색 → 조건 확인 → 필요하면 재검색 → 없으면 no_evidence.

    required: 결과 문서에 반드시 들어 있어야 할 조건 (예: ["9%Ni", "3G"]).
    재검색 전략 (LLM 없이도 동작하는 기본형):
      1회차: 원 질문
      2회차: 원 질문 + 빠진 조건어
      3회차: 빠진 조건어만으로 좁혀 검색
    LLM 에이전트가 직접 검색어를 다시 쓰고 싶으면 이 함수를 여러 번 부르면 된다.
    """
    policy = policy or RetrievalPolicy()
    required = required or []
    res = SearchResult("skipped")
    if not force and not policy.should_retrieve(query):
        return res
    q = query
    for rnd in range(policy.max_rounds):
        res.queries.append(q)
        hits = [p for p in retriever.search(q, 4 * top_k) if p.score >= policy.min_score or p.score == 0.0]
        hits = sorted(hits, key=lambda p: len(_missing(p, required)))[:top_k]      # 조건을 많이 갖춘 조각부터, 같으면 검색 점수 순
        # 한 조각 안에 조건이 모두 있어야 근거다 (서로 다른 문서의 조건을 섞어 맞추지 않는다)
        missing = _missing(hits[0], required) if hits else list(required)
        if hits and not missing:
            res.status, res.passages, res.missing = "ok", hits, []
            return res
        res.passages, res.missing = hits, missing
        q = f"{query} {' '.join(missing)}" if rnd == 0 else " ".join(missing or [query])
    res.status = "no_evidence"
    return res
