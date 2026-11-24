# Construction-Hazard-sLLM-finetuning_prac2026

건설업 사고사망 사례(SIF 아카이브)로 sLLM을 파인튜닝하여, **공종·작업명·작업상황을 입력하면 재해종류·기인물·유해위험요인·위험성 감소대책을 생성**하는 모델을 만들고, 산업안전 분야에서 어떤 sLLM이 가장 좋은지 비교하는 실습 프로젝트입니다.

## 과제

| 항목 | 내용 |
|---|---|
| 입력 | 공종 + 작업명, 작업상황 |
| 출력 | 재해종류, 기인물, 유해위험요인, 위험성 감소대책(여러 개) |
| 방식 | QLoRA / LoRA 파인튜닝 |
| 비교 모델 | EXAONE 3.5 7.8B, Mi:dm 2.0 Base 11.5B, Kanana 1.5 8B |
| 환경 | Google Colab T4 (16GB, bf16 미지원) → 4bit QLoRA + fp16 연산 |

## 데이터

- 원천: 한국산업안전보건공단 산업재해 고위험요인(SIF) 아카이브(2026-04-01), 건설업 시트
- 건수: 3,446건 (원인미상 제외)
- 분할: 연도 기준 train 2,745 (2013\~2021) / evaluation 371 (2022) / test 330 (2023\~2024)
- 라이선스: 공공누리 제3유형(출처표시, 변경금지). 데이터는 레포에 포함하지 않으며, 원본을 내려받아 코드로 재생성 ([data/README.md](data/README.md))

## 평가

| 지표 | 방식 |
|---|---|
| 재해종류, 기인물 | 분류 macro-F1 |
| 위험성 감소대책 | 집합 매칭 F1 |
| 유해위험요인 | Rubric (5 / 3 / 1점) |

## 사전 검증: fp16 스모크 테스트

T4는 bf16을 지원하지 않아, bf16으로 학습된 모델을 fp16으로 학습할 수 있는지 먼저 확인

| 모델 | 판정 | fp16 여유 | 학습 최대 메모리 | 속도 |
|---|---|---|---|---|
| Mi:dm 2.0 Base 11.5B | PASS | 8.2배 | 12.68GB | 4.75초/스텝 |
| Kanana 1.5 8B | PASS | 59.1배 | 9.51GB | 1.81초/스텝 |
| EXAONE 3.5 7.8B | 생략 | - | - | - |

EXAONE 3.5 7.8B는 [이전 실습](https://github.com/sycho73/EXAONE3.5-finetuning-QLoRA_prac2026)에서 같은 T4 환경으로 QLoRA 파인튜닝을 완료해 생략

자세한 방법·결과·코드는 [experiments/01_fp16_smoke_test](experiments/01_fp16_smoke_test/) 참고

## 기준선: few-shot과 조회 참고선

학습 전 원본 모델(예시 3개 few-shot)과, 작업상황을 보지 않고 작업명별 최빈 답을 내는 조회 참고선을 test 330건으로 측정

| 방식 | 재해종류 macro-F1 | 기인물 macro-F1 | 대책 매칭 F1 | 유해위험요인 (1~5) |
|---|---|---|---|---|
| 조회 (참고선) | 0.193 | 0.189 | 0.362 | - |
| few-shot EXAONE 3.5 7.8B | 0.094 | 0.021 | 0.369 | 2.53 |
| few-shot Mi:dm 2.0 Base 11.5B | 0.264 | 0.161 | 0.400 | 2.81 |
| few-shot Kanana 1.5 8B | 0.227 | 0.058 | 0.352 | 2.40 |

처음 보는 유형(66건)에서는 조회의 대책 F1이 0.199로 떨어지지만 few-shot Mi:dm은 0.395로 유지

자세한 방법·결과·코드는 [experiments/02_fewshot_baseline](experiments/02_fewshot_baseline/) 참고

## 문서

- [기본 설계](docs/design.md)

## 실험

| 번호 | 실험 | 내용 |
|---|---|---|
| 01 | [fp16 스모크 테스트](experiments/01_fp16_smoke_test/) | T4(fp16)에서 모델별 QLoRA 학습 가능 여부 확인 |
| 02 | [few-shot 기준선](experiments/02_fewshot_baseline/) | 학습 전 원본 모델 3종과 조회 참고선의 test 성능 측정 |

## 진행 상황

- [x] 설계
- [x] fp16 스모크 테스트 (Mi:dm, Kanana / EXAONE은 이전 실습으로 갈음)
- [x] 전처리 (정제·분할)
- [x] 작업상황 라벨링 (시범 30건 → 전체)
- [x] 기준선 측정 (few-shot 3종 + 조회 참고선)
- [ ] 모델별 파인튜닝 및 비교
