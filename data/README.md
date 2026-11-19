# 데이터

## 출처

본 저작물은 '한국산업안전보건공단'에서 작성하여 공공누리 제3유형으로 개방한 '산업재해 고위험요인(SIF) 아카이브'를 이용하였으며, 해당 저작물은 '공공데이터포털(<https://www.data.go.kr/data/15140383/fileData.do>)'에서 무료로 내려받을 수 있습니다.

- 라이선스: [공공누리 제3유형](https://www.kogl.or.kr/info/licenseType3.do) (출처표시, 변경금지)

## 구성

| 경로 | 내용 | 커밋 |
|---|---|---|
| `raw/` | 원본 xlsx (공공데이터포털에서 직접 내려받아 넣기) | X |
| `interim/cases.jsonl` | 전처리 결과 (`src/preprocess.py` 출력) | X |
| `interim/labels.jsonl` | 작업상황 라벨링 결과 (`src/label_situation.py` 출력) | X |
| `processed/{train,evaluation,test}.jsonl` | 학습용 파일 (`src/build_dataset.py` 출력) | X |

데이터는 원본·가공물 모두 커밋 X. 원본을 받아 `raw/`에 넣은 뒤 아래 순서로 다시 만들 수 있다.

```bash
pip install openpyxl anthropic
python src/preprocess.py                 # → interim/cases.jsonl
python src/label_situation.py --all      # → interim/labels.jsonl (ANTHROPIC_API_KEY 필요)
python src/build_dataset.py              # → processed/{train,evaluation,test}.jsonl
```

- 원본 파일명: `한국산업안전보건공단_산업재해 고위험요인(SIF) 아카이브_20260401.xlsx`
- 작업상황 라벨링 프롬프트: [prompts/label_situation.md](../prompts/label_situation.md). LLM 출력이라 다시 실행하면 문장이 조금 달라질 수 있다.

## cases.jsonl 필드

[설계 3절](../docs/design.md#3-데이터-샘플-구조) 구조를 따릅니다. 원본 값은 공백만 정리하고 내용은 바꾸지 않습니다.

| 필드 | 내용 |
|---|---|
| case_id | `C-{연번 4자리}` |
| split | train / evaluation / test ([설계 5절](../docs/design.md#5-분할-801010)) |
| input.공종, input.작업명 | 원본 열 |
| input.작업상황 | 비어 있음(`null`). 재해개요를 LLM으로 라벨링해 채울 예정 |
| output.재해종류, output.기인물 | 원본 열 |
| output.유해위험요인 | 원본 재해유발요인 열 |
| output.위험성감소대책 | `▶` 단위로 나눈 대책 목록. `-` 하위 항목은 `상위: 하위1, 하위2` 형태로 병합 |
| meta.연번, meta.단위작업명 | 원본 열 (학습에는 쓰지 않음) |
| meta.year | 재해개요에서 추출한 발생 연도 (분할 기준) |
| meta.재해개요 | 원본 열. 작업상황 라벨링의 원천 |

## processed/*.jsonl 필드

cases.jsonl과 같은 구조에서 두 가지만 다르다.

- `input.작업상황`: 라벨링 결과로 채움
- `meta`: 연번, year, 단위작업명만 남김. 재해개요는 사고 경위가 그대로 드러나 학습·평가 입력에 섞이면 안 되므로 뺀다.
