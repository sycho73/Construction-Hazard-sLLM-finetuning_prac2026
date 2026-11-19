"""전처리 결과 + 작업상황 라벨 → 분할별 학습용 파일.

    python src/build_dataset.py

- 입력: data/interim/cases.jsonl, data/interim/labels.jsonl
- 출력: data/processed/{train,evaluation,test}.jsonl (설계 3절 구조)
- 출력물은 원본의 파생물이므로 커밋하지 않는다(data/README.md 참고).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "data" / "interim" / "cases.jsonl"
LABELS = ROOT / "data" / "interim" / "labels.jsonl"
OUT_DIR = ROOT / "data" / "processed"

SPLITS = ("train", "evaluation", "test")
EXPECTED = {"train": 2745, "evaluation": 371, "test": 330}


def main() -> None:
    cases = [json.loads(l) for l in CASES.open(encoding="utf-8")]

    # 같은 사례가 여러 번 라벨링됐으면 마지막 성공 기록을 쓴다
    labels = {}
    for rec in map(json.loads, LABELS.open(encoding="utf-8")):
        if rec.get("작업상황"):
            labels[rec["case_id"]] = rec

    missing = [c["case_id"] for c in cases if c["case_id"] not in labels]
    assert not missing, f"작업상황 없는 사례 {len(missing)}건: {missing[:10]}"
    prompts = Counter(labels[c["case_id"]]["prompt_sha"] for c in cases)
    assert len(prompts) == 1, f"서로 다른 프롬프트로 만든 라벨이 섞임: {dict(prompts)}"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = {s: (OUT_DIR / f"{s}.jsonl").open("w", encoding="utf-8") for s in SPLITS}
    counts = Counter()
    for c in cases:
        sample = {
            "case_id": c["case_id"],
            "split": c["split"],
            "input": {**c["input"], "작업상황": labels[c["case_id"]]["작업상황"]},
            "output": c["output"],
            # 분석용(학습 입력·정답에는 쓰지 않음). 재해개요는 정답이 드러나므로 넣지 않는다.
            "meta": {k: c["meta"][k] for k in ("연번", "year", "단위작업명")},
        }
        files[c["split"]].write(json.dumps(sample, ensure_ascii=False) + "\n")
        counts[c["split"]] += 1
    for f in files.values():
        f.close()

    for s in SPLITS:
        assert counts[s] == EXPECTED[s], f"{s} {counts[s]} != {EXPECTED[s]}"
    print("저장:", {s: f"data/processed/{s}.jsonl ({counts[s]}건)" for s in SPLITS})
    print("라벨 프롬프트:", next(iter(prompts)))


if __name__ == "__main__":
    main()
