# SACV-Net · 음성 변조 보이스피싱 탐지

| 행사 | 기간 | 팀 · 역할 |
|---|---|---|
| 제22회 TOBIG's 컨퍼런스 | 2026.06 – 07 | 6인 팀 — 융합 모델 설계·구현, Ablation |

> 원 작업은 위 기간에 진행했고, 공개용으로 코드와 문서를 정리해 2026.12에 올렸습니다.

가족·지인 목소리로 변조한 음성(RVC)과 피싱 대본이 결합된 보이스피싱을, 통화 내용(텍스트)과 음성을 함께 보고 탐지하는 멀티모달 모델입니다.

## 결과

| 지표 | 값 |
|---|---|
| 텍스트·음성 융합 모델 정확도 | **99.8%** (F1 0.996) |
| "변조만 있는 정상 통화"(162건) 오탐 | 음성 단독 **40건 → 융합 0건** |
| 단일 모달리티 정확도 | 텍스트만 0.74–0.75 · 음성만 0.73–0.93 |

## 담당

- 참고 논문의 Late Fusion(점수 가중합) 구조 분석: 한쪽 모달리티 점수만 높아도 통과되는 구조라 "변조만 있고 피싱은 아닌" 통화에서 오탐이 생기는 원인 규명
- **Gated Cross-Attention 융합 구조** 설계·구현 (텍스트 = Query, 음성 = Key/Value, 게이트로 음성 기여도 학습)
- 융합 방식 3종(Late Fusion · Concat · Gated Cross-Attention)과 모달리티별 Ablation 실험 (이 저장소에는 Late·Gated 코드 포함)

## 구조

![architecture](assets/architecture.png)

- 게이트 `α`를 0으로 초기화해 학습 초기에는 텍스트에 의존하고, 음성 정보가 도움이 되는 만큼 비중을 키웁니다.
- 텍스트 토큰 attention과 cross-attention 가중치로 **위험 키워드와 변조 의심 구간(초 단위)**을 함께 제시합니다.

## 데이터 설계

정상 음성 / 피싱 대본 TTS / 정상 음성 변조 / 피싱 음성 변조의 4가지 경우로 데이터를 구성했습니다.
초기 라벨링에서는 텍스트만으로 정확도 100%가 나와 모델이 음성을 활용하지 않는 지름길이 존재했습니다. 이를 확인한 뒤 **피싱과 음성 변조가 동시에 성립할 때만 위험**으로 라벨을 재정의해, 두 모달리티를 모두 봐야 풀리는 문제로 만들었습니다.

## 파일

| 파일 | 내용 |
|---|---|
| `inference_engine.py` | SACV-Net 모델 정의, 추론 엔진(Whisper STT → 토크나이즈 → 융합 모델), XAI 시각화(위험 토큰·변조 구간) |
| `dataset.py` | 4가지 경우(정상·피싱 TTS·정상 변조·피싱 변조) jsonl 데이터셋, 고정 길이 자르기·음량 정규화, 위험 라벨 정의 |
| `late_fusion.py` | Ablation 기준선: 모달리티별 점수 가중합 |
| `train.py` | Gated / Late 융합 학습·평가, 위험 F1·AUC, "변조만 있는 정상 통화" 오탐 수, 학습된 게이트 값 기록 |

```bash
pip install -r requirements.txt
python train.py --train data/train.jsonl --val data/val.jsonl --test data/test.jsonl --model gated
python train.py --train data/train.jsonl --val data/val.jsonl --test data/test.jsonl --model late
python inference_engine.py   # 더미 입력으로 출력 텐서 형상 점검
```

학습 코드(`dataset.py`, `late_fusion.py`, `train.py`)는 실험 구성을 재현할 수 있도록 정리한 버전입니다. 음성 데이터는 포함하지 않았습니다.

## 기술 스택

Python · PyTorch · Hugging Face Transformers · KoBERT · HuBERT · Whisper · torchaudio
