"""SIF 아카이브(건설업) 원본 xlsx → 정제·분할된 사례 jsonl.

설계: docs/design.md 4절(전처리), 5절(분할)

    python src/preprocess.py

출력(data/interim/cases.jsonl)은 원본을 가공한 파생물이므로 커밋하지 않는다
(공공누리 제3유형: 변경금지). 원본과 이 스크립트로 언제든 다시 만들 수 있다.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "한국산업안전보건공단_산업재해 고위험요인(SIF) 아카이브_20260401.xlsx"
OUT = ROOT / "data" / "interim" / "cases.jsonl"

SHEET = "아카이브(건설업)"
FIRST_DATA_ROW = 5  # 3~4행은 병합된 2단 헤더
COLUMNS = ["연번", "공종", "작업명", "단위작업명", "재해종류", "재해개요", "기인물", "재해유발요인", "위험성감소대책"]  # B~J열

EXPECTED = {"raw": 3459, "unknown": 13, "total": 3446, "train": 2745, "evaluation": 371, "test": 330}

UNKNOWN_RE = re.compile(r"원인\s*미상")
YEAR_RE = re.compile(r"(20\d\d)\s*[년월.]")  # "2017월", "2020.10.24." 같은 표기 오류 포함


def norm(text: str) -> str:
    """내용은 바꾸지 않고 공백만 정리한다."""
    return re.sub(r"\s+", " ", str(text)).strip()


def split_year(year: int) -> str:
    if year <= 2021:
        return "train"
    if year == 2022:
        return "evaluation"
    return "test"


def parse_measures(raw: str) -> tuple[list[str], bool]:
    """대책 칸을 ▶ 단위 항목으로 나눈다. '-' 하위 항목은 "상위: 하위1, 하위2" 형태로 병합한다.

    (괄호로 묶으면 하위 항목 안의 괄호와 겹쳐 중첩되므로 콜론을 쓴다.)

    반환: (대책 목록, 하위 항목 병합 여부)
    """
    items: list[tuple[str, list[str]]] = []
    for line in str(raw).splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("▶"):
            items.append((norm(line.lstrip("▶")), []))
        elif line.startswith("-") and items:
            items[-1][1].append(norm(line.lstrip("-")))
        elif items:  # 줄바꿈으로 이어진 문장
            parent, subs = items[-1]
            if subs:
                subs[-1] = norm(subs[-1] + " " + line)
            else:
                items[-1] = (norm(parent + " " + line), subs)
        else:
            items.append((norm(line), []))

    merged = any(subs for _, subs in items)
    measures = [f"{p}: {', '.join(s)}" if s else p for p, s in items]
    return [m for m in measures if m], merged


def main() -> None:
    ws = load_workbook(RAW, read_only=True, data_only=True)[SHEET]
    rows = [
        r for r in ws.iter_rows(min_row=FIRST_DATA_ROW, min_col=2, max_col=10, values_only=True)
        if r[0] is not None
    ]
    assert len(rows) == EXPECTED["raw"], f"원본 행 수 {len(rows)} != {EXPECTED['raw']}"

    cases, unknown, merged_count, no_year = [], 0, 0, []
    for r in rows:
        rec = dict(zip(COLUMNS, r))
        if UNKNOWN_RE.search(str(rec["위험성감소대책"])):
            unknown += 1
            continue

        m = YEAR_RE.search(str(rec["재해개요"]))
        if not m:
            no_year.append(rec["연번"])
            continue
        year = int(m.group(1))

        measures, merged = parse_measures(rec["위험성감소대책"])
        merged_count += merged
        no = int(rec["연번"])
        cases.append({
            "case_id": f"C-{no:04d}",
            "split": split_year(year),
            "input": {
                "공종": norm(rec["공종"]),
                "작업명": norm(rec["작업명"]),
                "작업상황": None,  # 재해개요를 LLM으로 라벨링해 채운다 (설계 3절)
            },
            "output": {
                "재해종류": norm(rec["재해종류"]),
                "기인물": norm(rec["기인물"]),
                "유해위험요인": norm(rec["재해유발요인"]),
                "위험성감소대책": measures,
            },
            # 학습 입력·정답에는 쓰지 않는 원본 정보 (라벨링 원천, 분석용)
            "meta": {
                "연번": no,
                "year": year,
                "단위작업명": norm(rec["단위작업명"]),
                "재해개요": norm(rec["재해개요"]),
            },
        })

    assert not no_year, f"연도 추출 실패 연번: {no_year}"
    assert unknown == EXPECTED["unknown"], f"원인미상 {unknown} != {EXPECTED['unknown']}"
    assert len(cases) == EXPECTED["total"], f"전체 {len(cases)} != {EXPECTED['total']}"
    assert len({c["case_id"] for c in cases}) == len(cases), "case_id 중복"
    assert all(c["output"]["위험성감소대책"] for c in cases), "대책 없는 사례 존재"

    split_counts = Counter(c["split"] for c in cases)
    for s in ("train", "evaluation", "test"):
        assert split_counts[s] == EXPECTED[s], f"{s} {split_counts[s]} != {EXPECTED[s]}"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    n_measures = Counter(len(c["output"]["위험성감소대책"]) for c in cases)
    print(f"원본 {len(rows)}건 - 원인미상 {unknown}건 = {len(cases)}건")
    print("분할:", {s: split_counts[s] for s in ("train", "evaluation", "test")})
    print(f"하위 항목 병합: {merged_count}건")
    print("사례당 대책 수:", dict(sorted(n_measures.items())))
    print(f"저장: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
