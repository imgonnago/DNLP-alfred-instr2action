# changes.md

직접 구현·수정한 부분, 참고한 외부 자료, AI 사용 내역 기록.

---

## 1. 파일별 작성 방식

작성 방식은 네 단계로 구분한다.

| 표기 | 의미 |
|---|---|
| **직접** | 직접 작성. AI가 작성한 코드 없음 |
| **직접 + AI 리뷰** | 직접 작성한 코드를 AI가 검토해 버그를 지적했고, 수정은 직접 함 |
| **AI 예시 기반** | AI가 제시한 예시 코드를 바탕으로 직접 수정·통합함 |
| **AI 작성** | AI가 작성한 코드를 직접 읽고 실행해 결과를 확인함 |

### 1.1 코드

| 파일 | 내용 | 작성 방식 |
|---|---|---|
| `configs/base.yaml` | 경로, 공식 분할 매핑, 토큰 설정(최소 빈도·특수 토큰), HMM 스무딩 후보, Transformer 하이퍼파라미터, seed | 직접 |
| `src/utils.py` | 설정 로드, 경로 처리, seed 고정 | 직접 |
| `src/data_processing.py` | ALFRED `traj_data.json`에서 단계 지시문(`high_descs`)과 고수준 행동(`high_pddl`, NoOp 제외) 추출, 빈 문장·문장/행동 수 불일치·중복 제거, 분할별 jsonl과 리포트 저장 | 직접 |
| `src/vocab/make_vocab.py` | 정규식 토큰화(`[a-z]+\|\d+`, 소문자), train 빈도 기반 단어/행동 어휘 분리 구축, 특수 토큰을 어휘 앞에 추가, `encode`/`decode`, 어휘 저장·불러오기, 샘플 → ID 변환(`prepare`, `to_ids`) | 직접 + AI 리뷰 |
| `src/vocab/vocab_state.py` | valid/test 미등록어 비율(토큰·문장 단위), 행동 미등록 비율, 문장 → 토큰 → ID 예시 | 직접 + AI 리뷰 |
| `src/models/HMM.py` | 1차 HMM: 카운트, add-k 스무딩(실제 상태와 허용 단어 열에만 적용), Viterbi, NLL, 새 입력 예측, 저장·불러오기 | AI 예시 기반 (어휘를 클래스 안에서 불러오는 구조, NLL 추가 등은 직접) |
| `src/models/transformer.py` | Encoder/Decoder 블록(residual, LayerNorm, FFN), 토큰·위치 임베딩(learned), causal/padding 마스크, chunk 출력층(`chunk_size × 행동 수`) | 직접 + AI 리뷰. attention 계산은 `torch.nn.MultiheadAttention` 사용 |
| 〃 | 생성 루프(`predict_ids`), 체크포인트 불러오기(`load`) | AI 예시 기반 |
| `src/dataset.py` | 지시문을 `<sep>`로 잇기(`build_src`, 학습·추론 공용), 샘플 → (`src`, `tgt_in`, `tgt_out`) 텐서, 배치 패딩(`collate`) | 직접 + AI 리뷰 |
| 〃 | chunk 정답 생성(`chunk_targets`) | AI 예시 기반 |
| `src/train.py` | `--model`로 분기하는 학습 진입점. HMM: train으로 카운트 → valid로 k 선택. Transformer: 에폭마다 valid 평가 → valid 행동 정확도 최고 에폭 저장, 에폭별 결과와 배치별 loss 저장. 학습 단계에서 test는 사용하지 않음 | 직접 (AI가 제안한 파일 구조를 따름) + AI 리뷰 |
| `src/predict.py` | 저장된 체크포인트로 test 평가, 예측·지표 저장, 새 입력 예측 (HMM·Transformer 공용) | 직접 (AI가 제안한 뼈대를 따름) + AI 리뷰 |
| `src/evaluate.py` | 모델과 무관한 평가 함수(행동 정확도, 시퀀스 완전일치, 미등록어 포함 문장 정확도), 오류 분석용 예측 저장(`n_wrong` 포함) | AI 작성 |
| `src/plot.py` | Transformer 학습 곡선(`fig_training.png`), A/B/C test 결과 비교 그래프(`fig_compare.png`) | AI 작성 (색상·선 굵기는 직접 지정) |
| `etc/McNemar.py` | A/B/C 쌍별 McNemar 검정(샘플 단위·단계 단위, 정확 검정과 연속성 보정 χ²) | AI 작성 |
| `etc/n_wrong.py` | 틀린 단계 수(`n_wrong`) 기준으로 예측을 정렬해 출력 | AI 예시 기반 |
| `requirements.txt` | 실행에 필요한 패키지와 버전 | 직접 |

### 1.2 데이터·결과·문서

| 파일 | 내용 | 작성 방식 |
|---|---|---|
| `data/new_inputs.json` | 직접 만든 새 입력 5개 (기준, 미등록어, 경유지/목적지, 장거리 의존성, 조명 종류) | AI 작성 (입력의 목적은 오류 분석 결과에서 정함) |
| `data/vocab/*.json`, `vocab_result.txt`, `vocab_report.txt` | 어휘와 어휘 통계 | 직접 실행한 결과 |
| `outputs/`, `result/`, `*_new_inputs_result.txt` | 학습 기록, test 예측·지표, McNemar 결과, 새 입력 예측 결과 | 직접 실행한 결과 |
| `outputs/figures/*.png` | 학습 곡선, test 결과 비교 그래프 | `plot.py`(AI 작성)를 직접 실행한 결과 |
| `README.md` | 주제, 데이터, 설치·실행 방법, 결과 | 직접. 설치·실행 명령 부분은 AI 초안을 참고 |
| 보고서의 오류 분석 (사례 10개, 새 입력 해석) | 오류 유형 집계, 사례 선별과 원인 분석, McNemar 표 | AI 초안을 바탕으로 직접 검토·수정. 사례 10(pick_two)은 직접 분석 |

---

## 2. AI를 사용하지 않은 부분

- **주제와 실험 설계**: ALFRED 지시문 → 고수준 행동 계획이라는 과제, 계층형 로봇 시스템(상위 계획 모듈)이라는 동기, A(HMM) / B(Transformer) / C(B에서 chunk 크기만 바꾼 모델) 비교 구성
- **코드 작성**: 1.1 표에서 "직접"과 "직접 + AI 리뷰"로 표시한 파일의 코드 (데이터 전처리, 어휘 구축, Transformer 블록·모델 구조, 데이터셋, 학습·추론 스크립트)
- **실험 실행**: 데이터 다운로드와 전처리, 세 모델의 학습과 test 평가, 새 입력 예측, McNemar 검정과 그래프 생성의 실행
- **설계 결정**: 워드 기반 토큰화, 단어/행동 어휘 분리, `<unk>`를 어휘 앞쪽에 배치, 학습형 위치 임베딩 선택, 하이퍼파라미터 값 결정 (AI는 검토 의견만 제시)
- **README 작성**과 그래프 색상 지정

---

## 3. 주요 설계 결정

- **과제 정의**: 단계별 지시문 열을 입력으로 받아 단계별 고수준 행동 시퀀스를 출력. HMM은 관측열이 필요하므로 세 모델 모두 입력을 단계 지시문(`steps`)으로 통일함.
- **분할**: 공식 분할을 사용함(train / valid_seen → valid / valid_unseen → test).
- **토큰화**: 워드 기반 정규식 토큰화. 지시문 어휘가 작고 닫혀 있어(단어 어휘 1,222개, valid 미등록어 비율 0.10%) 서브워드가 필요하지 않았고, HMM 방출확률 P(단어|행동)을 단어 단위로 해석할 수 있으며, 세 모델이 같은 어휘를 쓰므로 공정하게 비교할 수 있음.
- **어휘 분리**: 입력(지시문 단어)과 출력(행동 기호)은 겹치지 않는 집합이므로 어휘를 분리함. HMM에서는 관측 집합과 상태 집합, Transformer에서는 인코더 임베딩과 디코더 임베딩·출력층에 해당함. 단어 최소 빈도 3(크기 1,222), 행동 최소 빈도 1(크기 606).
- **특수 토큰**: 단어 `<pad>`, `<unk>`, `<sep>` / 행동 `<pad>`, `<unk>`, `<bos>`, `<eos>`. 어휘 앞에 두어 `<pad>=0`, `<unk>=1`을 두 어휘에서 같은 ID로 고정함.
- **UNK 처리**: train의 희귀어(빈도 3 미만)도 `<unk>`로 바꿔 학습해, HMM은 P(`<unk>`|행동)을 실제 빈도로 추정하고 Transformer는 `<unk>` 임베딩을 학습.
- **A: HMM**: 지도학습(개수 세기, MLE)으로 π, A, B를 추정하고 Viterbi로 추론. 문장 방출은 단어들의 log P(단어|행동) 합(bag-of-words). 특수 토큰 상태와 `<pad>`, `<sep>` 열은 스무딩·정규화에서 제외해 확률 0으로 두었다. k는 valid 행동 정확도로 선택(후보 0.001, 0.01, 0.1, 1.0 → 0.01).
- **B/C: Transformer**: d_model 256, 헤드 4, 층 3, FFN 1024, dropout 0.1, batch 64, Adam, lr 0.0001, 40 에폭, seed 42. Vaswani et al.(2017) base 설정의 비율(FFN = 4 × d_model, 헤드당 64차원)은 유지하고 데이터 규모에 맞게 크기를 줄임.
- **위치 임베딩**: Vaswani et al.은 학습 길이보다 긴 시퀀스로 외삽할 가능성 때문에 sinusoidal 위치 인코딩을 택했지만, 두 방식의 성능이 거의 같았다고 보고함. 이 프로젝트는 train에서 최대 길이를 측정해 범위를 정했으므로(아래) 외삽이 필요 없어, BERT와 같은 학습형 위치 임베딩을 사용함.
- **최대 길이**: train 최대 입력 길이 392, 최대 출력 길이 20을 측정해 `max_src_len=400`, `max_tgt_len=25`로 설정. valid/test 최대 길이도 이 범위 안에 있음.
- **B와 C의 차이**: 같은 클래스·같은 설정에서 `chunk_size`만 변경(B = 1, C = 4). 위치 t의 j번째 출력이 t+j번째 행동을 예측. 추론에서는 디코더 호출 한 번에 행동 k개를 각각 argmax로 뽑으므로, 같은 chunk 안의 행동은 서로의 예측을 입력으로 보지 않음.
- **추론 길이 고정**: Transformer는 `<eos>` 대신 지시문 문장 수 T만큼 행동을 생성(greedy)하고, 특수 토큰은 출력하지 않음. HMM도 T개를 예측하므로 두 모델이 같은 조건에서 비교.
- **설정 선택 기준**: 세 모델 모두 valid 행동 정확도로 설정(HMM의 k, Transformer의 에폭)을 고르고, test는 선택이 끝난 뒤 `predict.py`로 한 번만 평가.
- **통계 검정**: 같은 test 샘플에 대한 두 모델의 정답 여부를 McNemar 검정(정확 검정)으로 비교하고, 비교 3번에 Bonferroni 보정을 적용. 같은 시연의 주석들은 독립이 아니므로 p값이 작게 추정될 수 있음을 한계로 기록.

---

## 4. 참고한 외부 코드·자료

- ALFRED 데이터셋(json Lite): https://github.com/askforalfred/alfred
- Shridhar et al., *ALFRED: A Benchmark for Interpreting Grounded Instructions for Everyday Tasks*, CVPR 2020
- Rabiner, *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition*, Proc. IEEE 1989 — HMM 표기와 Viterbi
- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017 — Transformer 구조, 하이퍼파라미터 비율, 위치 인코딩과 학습형 위치 임베딩 비교
- Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL 2019 — 특수 토큰 설계([PAD], [UNK], [SEP]로 문장 경계 표시)와 학습형 위치 임베딩
- Stern et al., *Blockwise Parallel Decoding for Deep Autoregressive Models*, NeurIPS 2018 — 한 위치에서 여러 미래 토큰을 예측하는 chunk 출력층
- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT), RSS 2023 — action chunking의 동기
- McNemar, *Note on the sampling error of the difference between correlated proportions or percentages*, Psychometrika 1947 — 짝지은 정답 여부 비교 검정
- PyTorch 공식 문서: `nn.MultiheadAttention`, `nn.Embedding`, `torch.utils.data`, `pad_sequence`

외부 저장소의 코드는 사용하지 않음.

---

## 5. AI 사용 내역

- 도구: Claude (Anthropic)
- 용도
  - **설계 검토**: 과제 정의(입력 형태), 어휘 분리와 특수 토큰 구성, UNK 처리, HMM 스무딩 범위, Transformer 최대 길이·하이퍼파라미터, 학습/평가 파일 구조(학습에서 test 분리), B·C 비교 조건
  - **코드 리뷰**: 전 파일의 버그 지적 (설정 키 불일치, 리스트 덮어쓰기, numpy 축·브로드캐스팅, HMM 행렬 방향, attention 마스크 인자 위치, `padding_idx` 위치, `ModuleList` 사용과 층 연결, 텐서 차원, softmax와 cross entropy 중복, argparse 타입, YAML 지수 표기, import 경로 등)
  - **예시 코드 작성**: HMM(count, smooth, viterbi, save/load), Transformer 생성 루프와 체크포인트 불러오기, `chunk_targets`, 학습·추론 스크립트 뼈대, `n_wrong.py`
  - **코드 작성**: `evaluate.py`, `plot.py`, `etc/McNemar.py`
  - **개념 설명**: HMM 구조와 원리(방출확률 P(단어|행동), 생성 모델과 판별 모델), Viterbi와 forward-backward, multi-head attention과 Q/K/V, 위치 임베딩과 위치 인코딩, action chunking, numpy axis·브로드캐스팅, 평가 지표 정의, McNemar 검정
  - **결과 분석 보조**: 오류 유형 집계(동사/인자 오류, Pickup/Put 불일치), 오류 사례 선별과 1차 원인 분석, 새 입력 5개 설계와 결과 해석, McNemar 결과 표, 학습 곡선 해석, 보고서의 오류·한계 서술 방향
  - **문서 작성**: 이 파일(`changes.md`)의 초안, README 설치·실행 명령 초안
- 오류 사례는 오류 유형별로 선별했으며 무작위 표본이 아님. AI가 제시한 원인은 가설이며, 보고서에 반영하기 전에 예측 파일과 대조해 직접 검토함.
- AI가 작성하거나 제안한 코드는 직접 읽고 실행해 결과를 확인했으며, 파일별 작성 방식은 1번 표에 기록함.