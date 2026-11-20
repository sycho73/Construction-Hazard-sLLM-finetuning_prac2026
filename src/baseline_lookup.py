"""조회 참고선: 작업상황을 보지 않고, train에서 같은 작업명 사례의 최빈 답을 낸다.

    python src/baseline_lookup.py --split test

- 재해종류, 기인물: 같은 작업명 train 사례의 최빈값
- 위험성감소대책: 같은 작업명 train 사례에서 자주 나온 대책 상위 3개 (사례당 대책 수 중앙값)
- 유해위험요인: 내지 않음 (필터링 방식으로 만들 수 없는 문장이라 비교 대상에서 제외)

출력: outputs/lookup/{split}/predictions.jsonl → src/evaluate.py로 채점
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
TOP_K_MEASURES = 3


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["evaluation", "test"])
    args = ap.parse_args()

    train = read_jsonl(DATA / "train.jsonl")
    by_work = defaultdict(list)
    for c in train:
        by_work[c["input"]["작업명"]].append(c["output"])
    overall = [c["output"] for c in train]

    def most_common(outputs: list[dict], field: str) -> str:
        return Counter(o[field] for o in outputs).most_common(1)[0][0]

    out_dir = ROOT / "outputs" / "lookup" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for c in read_jsonl(DATA / f"{args.split}.jsonl"):
            group = by_work.get(c["input"]["작업명"]) or overall  # train에 없는 작업명이면 전체 최빈
            measures = Counter(m for o in group for m in o["위험성감소대책"]).most_common(TOP_K_MEASURES)
            pred = {
                "case_id": c["case_id"],
                "재해종류": most_common(group, "재해종류"),
                "기인물": most_common(group, "기인물"),
                "유해위험요인": None,
                "위험성감소대책": [m for m, _ in measures],
            }
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
    print(f"저장: {(out_dir / 'predictions.jsonl').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
