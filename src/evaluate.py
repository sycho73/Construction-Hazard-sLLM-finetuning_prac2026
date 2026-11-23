"""예측 결과 채점 (설계 6절).

    python src/evaluate.py outputs/lookup/test/predictions.jsonl

predictions.jsonl 한 줄 형식 (모든 방식 공통):
    {"case_id": "C-0004", "재해종류": "...", "기인물": "...",
     "유해위험요인": "..." 또는 null, "위험성감소대책": ["...", ...]}

지표
- 재해종류, 기인물: macro-F1 (정답 1개, 값 완전일치). 참고로 정확도도 함께 낸다.
- 위험성감소대책: 집합 매칭 F1. LLM이 정답·예측 대책 쌍마다 같은 조치인지 판정하고,
  정답 하나와 예측 하나가 한 번씩만 짝지어지도록 최대 매칭을 구해 정밀도·재현율·F1을 사례별로 낸 뒤 평균한다.
- 유해위험요인: LLM 루브릭 5/3/1점 평균. 방식 자체가 유해위험요인을 내지 않으면(전부 null, 예: 조회 참고선)
  채점하지 않고, 내야 하는데 빈 사례는 최저점 1점으로 센다(형식 위반이 평균에서 빠져 점수가 오르지 않도록).
- 위 지표를 test 전체와 'train에 없던 그룹키(단위작업명, 기인물, 재해종류)' 사례로 나눠 낸다.

출력: 예측 파일과 같은 폴더의 metrics.json (숫자만 있어 커밋 가능)
LLM 판정 결과는 data/interim/judge_cache.jsonl 에 저장해 같은 비교를 다시 호출하지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
CACHE = ROOT / "data" / "interim" / "judge_cache.jsonl"
PROMPT_MEASURES = ROOT / "prompts" / "judge_measures.md"
PROMPT_HAZARD = ROOT / "prompts" / "judge_hazard.md"

JUDGE_MODEL = "claude-opus-5-5"
JUDGE_EFFORT = "medium"

MEASURES_SCHEMA = {
    "type": "object",
    "properties": {
        "matches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"gold": {"type": "integer"}, "pred": {"type": "integer"}},
                "required": ["gold", "pred"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["matches"],
    "additionalProperties": False,
}
HAZARD_SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer", "enum": [1, 3, 5]}, "reason": {"type": "string"}},
    "required": ["score", "reason"],
    "additionalProperties": False,
}


# ---------- 공통 ----------

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8")]


def load_env() -> None:
    env = ROOT / ".env"
    if "ANTHROPIC_API_KEY" in os.environ or not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


# ---------- 분류 지표 ----------

def macro_f1(gold: list[str], pred: list[str]) -> float:
    """정답·예측에 나온 모든 라벨의 F1을 같은 비중으로 평균 (sklearn f1_score(average='macro')와 같음)."""
    scores = []
    for label in set(gold) | set(pred):
        tp = sum(g == label and p == label for g, p in zip(gold, pred))
        fp = sum(g != label and p == label for g, p in zip(gold, pred))
        fn = sum(g == label and p != label for g, p in zip(gold, pred))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(scores) / len(scores)


# ---------- 대책 매칭 ----------

def max_matching(pairs: set[tuple[int, int]], n_gold: int) -> int:
    """정답 하나·예측 하나가 한 번씩만 짝지어지는 최대 매칭 수 (이분 매칭)."""
    adj = defaultdict(list)
    for g, p in pairs:
        adj[g].append(p)
    owner: dict[int, int] = {}

    def augment(g: int, seen: set[int]) -> bool:
        for p in adj[g]:
            if p in seen:
                continue
            seen.add(p)
            if p not in owner or augment(owner[p], seen):
                owner[p] = g
                return True
        return False

    return sum(augment(g, set()) for g in range(n_gold))


class Judge:
    def __init__(self) -> None:
        load_env()
        self.client = anthropic.Anthropic(max_retries=5)
        self.prompts = {"measures": PROMPT_MEASURES.read_text(encoding="utf-8"),
                        "hazard": PROMPT_HAZARD.read_text(encoding="utf-8")}
        self.prompt_sha = {k: sha(v) for k, v in self.prompts.items()}
        self.lock = threading.Lock()
        self.cache: dict[str, dict] = {}
        if CACHE.exists():
            for rec in read_jsonl(CACHE):
                self.cache[rec["key"]] = rec["result"]
        self.calls = 0

    def _ask(self, kind: str, user: str, schema: dict) -> dict:
        key = sha(f"{JUDGE_MODEL}|{JUDGE_EFFORT}|{self.prompt_sha[kind]}|{user}")
        if key in self.cache:
            return self.cache[key]
        resp = self.client.beta.messages.create(
            model=JUDGE_MODEL,
            max_tokens=4000,
            system=self.prompts[kind],
            messages=[{"role": "user", "content": user}],
            output_config={"effort": JUDGE_EFFORT, "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason != "end_turn":
            raise RuntimeError(f"판정 실패: stop_reason={resp.stop_reason}")
        result = json.loads(next(b.text for b in resp.content if b.type == "text"))
        with self.lock:
            self.cache[key] = result
            self.calls += 1
            with CACHE.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "kind": kind, "result": result}, ensure_ascii=False) + "\n")
        return result

    def measures(self, gold: list[str], pred: list[str]) -> dict:
        if not pred:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        pairs = {(i, j) for i, g in enumerate(gold) for j, p in enumerate(pred) if g == p}  # 완전일치는 판정 없이 인정
        if len(pairs) < len(gold) * len(pred):
            user = "정답 대책:\n" + "\n".join(f"{i}. {g}" for i, g in enumerate(gold)) + \
                   "\n\n예측 대책:\n" + "\n".join(f"{j}. {p}" for j, p in enumerate(pred))
            for m in self._ask("measures", user, MEASURES_SCHEMA)["matches"]:
                if 0 <= m["gold"] < len(gold) and 0 <= m["pred"] < len(pred):
                    pairs.add((m["gold"], m["pred"]))
        matched = max_matching(pairs, len(gold))
        p, r = matched / len(pred), matched / len(gold)
        return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if matched else 0.0}

    def hazard(self, gold: dict, pred: dict) -> int:
        user = (f"정답 유해위험요인: {gold['유해위험요인']}\n(재해종류: {gold['재해종류']}, 기인물: {gold['기인물']})\n\n"
                f"예측 유해위험요인: {pred['유해위험요인']}\n(재해종류: {pred['재해종류']}, 기인물: {pred['기인물']})")
        return self._ask("hazard", user, HAZARD_SCHEMA)["score"]


# ---------- 집계 ----------

def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    res = {"n": n}
    for field in ("재해종류", "기인물"):
        gold = [r["gold"][field] for r in rows]
        pred = [r["pred"].get(field) or "" for r in rows]
        res[field] = {"macro_f1": round(macro_f1(gold, pred), 4),
                      "accuracy": round(sum(g == p for g, p in zip(gold, pred)) / n, 4)}
    res["위험성감소대책"] = {k: round(sum(r["measures"][k] for r in rows) / n, 4)
                       for k in ("precision", "recall", "f1")}
    scored = [r["hazard"] for r in rows if r["hazard"] is not None]
    res["유해위험요인"] = ({"rubric_mean": round(sum(scored) / len(scored), 4), "n_scored": len(scored)}
                      if scored else None)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    args.predictions = args.predictions.resolve()

    preds = {p["case_id"]: p for p in read_jsonl(args.predictions)}
    split = args.predictions.parent.name if args.predictions.parent.name in ("evaluation", "test") else "test"
    gold_cases = read_jsonl(DATA / f"{split}.jsonl")
    missing = [c["case_id"] for c in gold_cases if c["case_id"] not in preds]
    assert not missing, f"예측 없는 사례 {len(missing)}건: {missing[:10]}"

    key = lambda c: (c["meta"]["단위작업명"], c["output"]["기인물"], c["output"]["재해종류"])
    seen_keys = {key(c) for c in read_jsonl(DATA / "train.jsonl")}

    judge = Judge()
    produces_hazard = any(p.get("유해위험요인") for p in preds.values())

    def hazard_score(gold: dict, pred: dict) -> int | None:
        if not produces_hazard:
            return None
        return judge.hazard(gold, pred) if pred.get("유해위험요인") else 1

    def score(c: dict) -> dict:
        gold, pred = c["output"], preds[c["case_id"]]
        return {
            "gold": gold,
            "pred": pred,
            "unseen": key(c) not in seen_keys,
            "measures": judge.measures(gold["위험성감소대책"], pred.get("위험성감소대책") or []),
            "hazard": hazard_score(gold, pred),
        }

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(score, gold_cases))

    metrics = {
        "predictions": str(args.predictions.relative_to(ROOT)).replace("\\", "/"),
        "split": split,
        "judge": {"model": JUDGE_MODEL, "effort": JUDGE_EFFORT, "prompt_sha": judge.prompt_sha},
        "all": summarize(rows),
        "unseen_group": summarize([r for r in rows if r["unseen"]]),
    }
    out = args.predictions.parent / "metrics.json"
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"새 판정 호출 {judge.calls}건, 저장: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
