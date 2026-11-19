"""재해개요 → 작업상황 LLM 라벨링 (설계 3절 '작업상황 작성 규칙').

    python src/label_situation.py --pilot 30   # train에서 무작위 30건 시범
    python src/label_situation.py --all        # 전체 3,446건

- 입력: data/interim/cases.jsonl (src/preprocess.py 출력)
- 출력: data/interim/labels.jsonl (사례당 한 줄, 이미 있는 case_id는 건너뛰어 이어서 실행 가능)
- 시범 실행 시 data/interim/pilot_review.md 에 재해개요·작업상황 대조표를 만든다.
- 출력물은 원본의 파생물이므로 커밋하지 않는다(data/README.md 참고).

API 키는 환경변수 ANTHROPIC_API_KEY 또는 레포 루트의 .env 에서 읽는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import anthropic

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "data" / "interim" / "cases.jsonl"
LABELS = ROOT / "data" / "interim" / "labels.jsonl"
REVIEW = ROOT / "data" / "interim" / "pilot_review.md"
PROMPT = ROOT / "prompts" / "label_situation.md"

MODEL = "claude-opus-5-5"
EFFORT = "medium"
SEED = 42

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {"작업상황": {"type": "string"}},
    "required": ["작업상황"],
    "additionalProperties": False,
}

# 작업상황에 남으면 안 되는 표현(결과·경위·결함·식별 정보). 걸리면 검수 대상으로 표시만 한다.
FLAG_PATTERNS = {
    "결과": r"사망|숨지|부상|다쳐|중상|화상|질식",
    "경위": r"떨어져|떨어지|추락하|깔려|깔리|끼여|끼이|부딪|넘어지|넘어져|전도되|붕괴되|무너져|균형을|중심을 잃|미끄러",
    "결함": r"미설치|미착용|미체결|미실시|미배치|미작성|않[은았고]|없이",
    "위험표현": r"위험",
    "식별": r"20\d\d|○○|피재자|재해자|\d+세|외국인",
}


def load_env() -> None:
    env = ROOT / ".env"
    if "ANTHROPIC_API_KEY" in os.environ or not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def flags(text: str) -> list[str]:
    return [name for name, pat in FLAG_PATTERNS.items() if re.search(pat, text)]


def user_message(case: dict) -> str:
    i = case["input"]
    return f"공종: {i['공종']}\n작업명: {i['작업명']}\n재해개요: {case['meta']['재해개요']}"


def label_one(client: anthropic.Anthropic, system: str, case: dict) -> dict:
    resp = client.beta.messages.create(
        model=MODEL,
        max_tokens=4000,
        system=system,
        messages=[{"role": "user", "content": user_message(case)}],
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # 안전 분류기가 거절하면 서버가 다른 모델로 재시도
    )
    rec = {
        "case_id": case["case_id"],
        "작업상황": None,
        "stop_reason": resp.stop_reason,
        "model": resp.model,
        "input_tokens": resp.usage.input_tokens,
        "output_tokens": resp.usage.output_tokens,
    }
    if resp.stop_reason == "end_turn":
        text = next(b.text for b in resp.content if b.type == "text")
        rec["작업상황"] = json.loads(text)["작업상황"].strip()
        rec["flags"] = flags(rec["작업상황"])
    return rec


def write_review(cases: dict, labels: list[dict]) -> None:
    lines = ["# 작업상황 라벨링 시범 검수", "",
             "각 사례에서 작업상황에 결과·경위·결함·식별 정보가 남았는지, 재해개요에 없는 내용을 지어냈는지 확인한다.", ""]
    for n, rec in enumerate(labels, 1):
        c = cases[rec["case_id"]]
        flag = ", ".join(rec.get("flags") or []) or "-"
        lines += [
            f"## {n}. {rec['case_id']} ({c['input']['작업명']} / {c['output']['재해종류']})",
            "",
            f"- 재해개요: {c['meta']['재해개요']}",
            f"- **작업상황: {rec['작업상황']}**",
            f"- 자동 검사: {flag}",
            "- 판정: ",
            "",
        ]
    REVIEW.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", type=int, metavar="N", help="train에서 무작위 N건")
    g.add_argument("--all", action="store_true", help="전체 사례")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    load_env()
    system = PROMPT.read_text(encoding="utf-8")
    prompt_sha = hashlib.sha256(system.encode("utf-8")).hexdigest()[:12]

    cases = {c["case_id"]: c for c in map(json.loads, CASES.open(encoding="utf-8"))}
    if args.pilot:
        train = sorted(cid for cid, c in cases.items() if c["split"] == "train")
        targets = random.Random(SEED).sample(train, args.pilot)
    else:
        targets = list(cases)

    done = {}
    if LABELS.exists():
        for rec in map(json.loads, LABELS.open(encoding="utf-8")):
            if rec.get("작업상황") and rec.get("prompt_sha") == prompt_sha:
                done[rec["case_id"]] = rec
    todo = [cid for cid in targets if cid not in done]
    print(f"대상 {len(targets)}건, 완료 {len(targets) - len(todo)}건, 이번 실행 {len(todo)}건 "
          f"(model={MODEL}, effort={EFFORT}, prompt={prompt_sha})")

    client = anthropic.Anthropic(max_retries=5)
    lock = threading.Lock()
    failed = []
    with LABELS.open("a", encoding="utf-8") as f, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(label_one, client, system, cases[cid]): cid for cid in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            cid = futures[fut]
            try:
                rec = fut.result()
            except anthropic.APIError as e:
                failed.append((cid, repr(e)))
                continue
            rec.update(prompt_sha=prompt_sha, effort=EFFORT,
                       labeled_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            if rec["작업상황"] is None:
                failed.append((cid, f"stop_reason={rec['stop_reason']}"))
            else:
                done[cid] = rec
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if k % 50 == 0:
                print(f"  {k}/{len(todo)}")

    labeled = [done[cid] for cid in targets if cid in done]
    flagged = [r for r in labeled if r.get("flags")]
    tok_in = sum(r["input_tokens"] for r in labeled)
    tok_out = sum(r["output_tokens"] for r in labeled)
    print(f"완료 {len(labeled)}/{len(targets)}건, 실패 {len(failed)}건, 자동 검사 표시 {len(flagged)}건")
    print(f"토큰: 입력 {tok_in:,} / 출력 {tok_out:,} (이번 대상 전체 기준)")
    for cid, err in failed:
        print("  실패:", cid, err)

    if args.pilot:
        write_review(cases, labeled)
        print(f"검수표: {REVIEW.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
