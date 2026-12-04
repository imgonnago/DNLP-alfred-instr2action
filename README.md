# DNLP alfred-instr2action
**자연어 지시문 기반 로봇 행동 계획 생성: HMM과 Transformer, Action Chunking 비교**

※실제 로봇이나 시뮬레이터를 사용하지 않고, 고수준 계획만 offline으로 평가하여 **로봇 행동 계획** 생성

## 설치

### 1. 환경

- Python 3,10
- 테스트 환경: RTX 4070 Super 12GB (Ubuntu / WSL), CPU에서도 실행 가능

```
git clone https://github.com/imgonnago/DNLP-alfred-instr2action.git
cd DNLP-alfred-instr2action

conda create -n nlp python=3.10 -y
conda activate nlp
pip install -r requirements.txt
```

> PyTorch는 사용하는 CUDA 버전에 맞게 설치하는 것을 권장함.
(https://pytorch.org/get-started/locally/)

---
### 2. 데이터 다운로드
**사용 데이터셋** : [ALFRAD](https://github.com/askforalfred/alfred/tree/master/data)(Lite 35MB):

> 본 프로젝트에서는 **지시문**과 **행동 시퀀스**만 사용.

```
# 7z 설치
# 맥 brew install p7zip
sudo apt install p7zip-full # 리눅스  
mkdir -p data
cd data
wget https://ai2-vision-alfred.s3-us-west-2.amazonaws.com/json_2.1.0.7z
# 압축 풀기
7z x json_2.1.0.7z   
# 압축 파일 삭제   
rm json_2.1.0.7z      
cd ..                       
```
결과 폴더 구조:
```
data/json_2.1.0/
  train/
  valid_seen/
  valid_unseen/
```
만약 다른 경로를 사용한다면 `configs/base.yaml`의 `paths.raw_dir`에서 바꿀 수 있음.

## 실행

실행 명령은 저장소 루트에서 `python -m`형식으로 실행함. `python src/...py`처럼 파일 경로로 실행하면 `src` 모듈을 찾지 못함. 

### 1. 데이터 전처리
`traj_data.json`에서 단계 지시문과 고수준 행동을 추출한 뒤, 빈 문장 및 문장/행동 수 불일치/중복을 제거.
```
python -m src.data_processing
```
- 출력: `data/processed/{train,valid,test}.jsonl`, `data/processed/extract_report.json`
- 분할: train = `train`, valid = `valid_seen`, test = `valid_unseen` (공식 분할 사용)

---
### 2. vocab 구축
입력(지시문)과 출력(행동)은 서로 겹치지 않는 집합이므로 어휘를 분리하여 구성함. HMM에서 각각 **관측 집합(방출), 상태 집합(hidden)**이 되고, transformer에서는 인코더 입력 임베딩과 디코더 입력 및 출력층에 쓰임. 단어는 희귀어를 `<unk>`으로 쓰기 위해 **최소 빈도 3**, 행동은 train에 한번이라도 등장한 모든 행동을 유지 해야 하므로 **최소 빈도 1**로 설정.

- **train : 21004**
- **valid : 820**
- **test : 815**
- **words vocab (vocab_words.json)**

|min_freq|special|size|
|--------|--------|----|
| 3 |`<pad>`, `<unk>`, `<sep>`| 1222|

- **action vocab (vocab_actions.json)**

|min_freq|special|size|
|--------|--------|----|
| 1 |`<pad>`, `<unk>`, `<bos>`, `<eos>`| 606|

> vocab_result.txt 파일 참고

---
### 3. 학습
train으로 학습 하고 valid로 설정을 변경. **test는 학습 단계에서 사용하지 않음.**
```
# A: HMM — train으로 카운트, valid로 스무딩 k 선택
python -m src.train --model hmm

# B: Transformer (chunk_size = 1)
python -m src.train --model transformer --chunk_size 1 --epochs 40 --lr 0.0001 > transformer_train_result_b.txt

# C: Transformer (chunk_size = 4, 그 외 설정은 B와 동일)
python -m src.train --model transformer --chunk_size 4 --epochs 40 --lr 0.0001 > transformer_train_result_c.txt
```

- HMM 출력: `outputs/hmm/hmm.npz`, `outputs/hmm/hmm_valid.json`(k별 valid 결과(1.0, 0.1, 0.01, 0.001), 선택한 k)

- Transformer 출력: `outputs/transformer/transformer_k{chunk_size}.pt` (valid 행동 정확도가 가장 높은 에폭), `outputs/transformer/transformer_k{chunk_size}_valid.json` (에폭별 loss와 valid 결과)

- 하이퍼파라미터와 seed는 `configs/base.yaml/seed`, `configs/base.yaml/transformer`,`configs/base.yaml/hmm` 참고.

---
### 4. test 평가
저장된 체크포인트를 불러와 test 전체를 평가하고, 오류 분석용 예측을 저장.

```
python -m src.predict --model hmm --ckpt outputs/hmm/hmm.npz --split test \
    --save_preds outputs/hmm/test_preds.jsonl --save_metrics outputs/hmm/test_metrics.json

python -m src.predict --model transformer --ckpt outputs/transformer/transformer_k1.pt --split test \ --save_preds outputs/transformer/test_preds_k1.jsonl --save_metrics outputs/transformer/test_metrics_k1.json

python -m src.predict --model transformer --ckpt outputs/transformer/transformer_k4.pt --split test \ --save_preds outputs/transformer/test_preds_k4.jsonl --save_metrics outputs/transformer/test_metrics_k4.json
```
 - 출력 지표: 행동 정확도(step accuracy), 시퀀스 완전일치(sequence exact match), 미등록어 포함 문장 정확도

---
### 5. 새 입력 예측
`examples/new_inputs.jaon`에 샘플마다 문장 리스트를 추가. 문장 수만큼 행동을 예측.
```
# Example
[
  ["Walk to the fridge.", "Take out the apple.", "Go to the sink.", "Put the apple in the sink."]
]
```

```
# HMM
python -m src.predict --model hmm --ckpt outputs/hmm/hmm.npz --input examples/new_inputs.json
# Transformer
python -m src.predict --model transformer --ckpt outputs/transformer/transformer_k1.pt --input examples/new_inputs.json
```

학습된 모델 체크포인트는 올리지 않음. 위 1~3단계로 재학습하면 `base.yaml`의 `seed`42로 같은 설정 재현 가능.

## 어휘 결과

### Example

```
# 1
entence : Take right, take another right, walk to chair
tokens : ['take', 'right', 'take', 'another', 'right', 'walk', 'to', 'chair']
ID : [28, 9, 28, 288, 9, 12, 4, 76]
```

```
# 2
sentence : Go right and then right again and turn to the right to face the toilet.
tokens : ['go', 'right', 'and', 'then', 'right', 'again', 'and', 'turn', 'to', 'the', 'right', 'to', 'face', 'the', 'toilet']
ID : [19, 9, 6, 20, 9, 91, 6, 5, 4, 3, 9, 4, 22, 3, 47]
```

```
# 3
sentence : Carry the remote to the floor lamp that is to the left of the bright red chair
tokens : ['carry', 'the', 'remote', 'to', 'the', 'floor', 'lamp', 'that', 'is', 'to', 'the', 'left', 'of', 'the', 'bright', 'red', 'chair']
ID : [134, 3, 118, 4, 3, 126, 64, 46, 55, 4, 3, 10, 7, 3, 1, 162, 76]
```

### OOV Rate

```
Valid(original: valid_seen)
==================================================
[words oov] : 0.10%, [sequence with oov] : 0.95%
==================================================
[actions oov] : 0.00%, [samples with oov] : 0.00%
```

```
test(original: valid_unseen)
==================================================
[words oov] : 0.08%, [sequence with oov] : 0.87%
==================================================
[actions oov] : 0.59%, [samples with oov] : 3.68%
```
## 평가 결과
**A(HMM), B(Transformer[chunk_size=1]), C(Transformer[chunk_size=4])**

B와 C는 청크 길이 외 모든 설정이 같음.

### 1. 학습 loss 그래프

![figure1](https://github.com/user-attachments/assets/060b5e48-7328-48c1-bd39-1329dab144bf)

> B, C 모델 모두 안정하게 수렴함. valid acc는 C가 더 높았고, 두 모델 모두 A보다 높은 valid acc를 보임.
> A는 상태 행렬과 방출 행렬, 상태 전이 행렬의 lookup table을 사용하므로, train 상태가 곧 valid 상태와 같음.


### 2. A, B, C 간 Test result 비교
![figure2](https://github.com/user-attachments/assets/c20554b6-e205-4220-bf6b-00161e5839a3)
- 행동 정확도 = (전체 샘플에서 맞힌 단계 수의 합) / (전체 단계 수의 합)
- 시퀀스 완전일치 = (모든 단계를 맞힌 샘플 수) / (전체 샘플 수)
- OOV 문장 정확도 = (미등록어가 들어간 문장 중 행동을 맞힌 문장 수) / (미등록어가 들어간 문장 수)
- 행동 정확도, 시퀀스 완전 일치율, OOV 문장 정확도(n=44)

> 행동 정확도는 A < B, C 간의 차이가 확실함. 행동 정확도는 약 5%p 향상. 문장 약 260개 정도의 차이 
> 시퀀스 완전 일치율은 A 34.9% -> B,B 59.8%로 약 25%p 향상.
> B와 C의 차이가 거의 없음. 행동 정확도 차이는 0.36%p, 문장 약 18개 차이. 시퀀스 일치율은 완전히 같음. OOV 문장 정확도 차이 59.1% - 65.9%는 n=44에서 문장 3개 차이로 신뢰구간 +-14%p 정도라서 의미 있는 차이라고 할 수 없음.  


### 3. McNemar 검정
![figure3](https://github.com/user-attachments/assets/2137c227-b98f-4f4e-b2f0-54fbea1338b2)
> a,b 지표에서 A와 B, C모델 모두 성능차이가 유의함. 
> B와 C사이에는 유의하지 않음.


## 오류 분석
 
- 대상: test(valid_unseen) 815개 샘플, 5,068개 단계
- 모델: A = HMM(k=0.01), B = Transformer(chunk=1), C = Transformer(chunk=4)
- 자료: `outputs/hmm/test_preds.jsonl`, `outputs/transformer/test_preds_k1.jsonl`, `outputs/transformer/test_preds_k4.jsonl`
- 사례 선정: 무작위 표본이 아니라 **오류 유형별로 대표적인 사례를 선별**함. 10개 사례는 모두 서로 다른 시연(task_id)에서 고름. ALFRED는 시연 하나에 주석(지시문)이 여러 개 달려 있으므로, 같은 시연의 샘플은 정답이 같고 서로 독립이 아님.
- 표기: 정답과 같으면 ✓, 미등록어(train 어휘에 없는 단어)는 **굵게**


### 1. 오류 유형 요약
 
| | A: HMM | B: chunk=1 | C: chunk=4 |
|---|---|---|---|
| 틀린 단계 수 | 1,058 | 798 | 780 |
| 동사 오류 (행동 종류가 틀림) | 89 (8.4%) | 170 (21.3%) | 156 (20.0%) |
| 인자 오류 (동사는 맞고 물체·장소가 틀림) | 969 (91.6%) | 628 (78.7%) | 624 (80.0%) |
| Pickup/Put 물체 불일치 ¹ | 274 / 897 (30.5%) | 13 / 895 (1.5%) | 34 / 894 (3.8%) |
| 미등록어 포함 문장 정확도 (n=44) | 63.6% | 59.1% | 65.9% |
 
¹ `PutObject_X_*`의 X가 직전 `PickupObject_Y`의 Y와 다른 비율. 정답(gold)에서는 0 / 925 (0%).
 
샘플 단위로 보면 815개 중 222개는 세 모델 모두 완전히 맞혔고, 234개는 세 모델 모두 하나 이상 틀림. 이 234개 중 30개는 test에만 있는 행동 조합(train 어휘에 없는 행동)이 정답에 포함되어 어떤 모델도 맞힐 수 없음.
 
반복적으로 나타난 패턴:
- **floorlamp → desklamp**: 정답이 `GotoLocation_floorlamp`인 101개 중 `desklamp`로 예측한 수 A 15, B 23, C 24
- **싱크대에 놓기 → 씻기**: 정답이 `PutObject_*_sinkbasin`인 117개 중 `CleanObject`로 예측한 수 A 2, B 7, C 0

## 2. 사례 분석 (10개)
 
### 사례 1. HMM이 집은 물체와 다른 물체를 내려놓음 — 장거리 의존성
`pick_and_place_simple` · trial_T20190906_185530_954329
 
| # | 지시문 | 정답 | A | B | C |
|---|---|---|---|---|---|
| 1 | Pick up the baseball bat from the corner of the room | PickupObject_baseballbat | ✓ | ✓ | ✓ |
| 2 | Turn around and walk over to the side of the bed | GotoLocation_bed | ✓ | ✓ | ✓ |
| 3 | Put the bat down on the bed just right of the green books | PutObject_baseballbat_bed | PutObject_cellphone_bed | ✓ | ✓ |
 
**원인**: 마지막 문장은 "baseball bat"이 아니라 "bat"이라고만 말함. HMM은 직전 행동(`GotoLocation_bed`)에서 오는 전이와 이 문장의 단어만 보므로, 두 단계 앞에서 집은 물체를 반영할 수 없음. 침대에 놓는 물체로 흔한 cellphone이 선택된 것으로 보임. Transformer는 디코더가 이전 행동 전체(`PickupObject_baseballbat` 포함)를 보므로 맞춤. 1번 표의 Pickup/Put 불일치가 A 30.5% → B 1.5%로 줄어든 것이 같은 현상.
 
### 사례 2. 여러 장소가 언급된 문장에서 최종 목적지를 놓침
`pick_cool_then_place_in_recep` · trial_T20190909_102710_795182
 
| # | 지시문 | 정답 | A | B | C |
|---|---|---|---|---|---|
| 0 | Walk ahead and veer left after getting to the counter on the left, Walk to the sink ... | GotoLocation_sinkbasin | GotoLocation_countertop | GotoLocation_countertop | GotoLocation_countertop |
| 3 | Place the tomato in the fridge ... | CoolObject_tomato | CoolObject_apple | ✓ | ✓ |
 
**원인**: 첫 문장에 counter(경유지)와 sink(목적지)가 모두 나옴. HMM은 단어 순서를 보지 않는 bag-of-words 방출이라 둘을 구분할 수 없고, train 최빈 행동인 countertop(10,069회) 쪽으로 기울게 됨. Transformer도 같은 오류를 냈으므로 위치 정보가 있어도 "경유지 vs 목적지"를 학습하지 못한 것으로 보임. 같은 문장 구조의 다른 샘플(trial_T20190908_112034_166152 등)에서도 세 모델이 모두 countertop으로 예측. 3번 단계의 HMM 오류(tomato → apple)는 사례 1과 같은 장거리 의존성 문제.
 
### 사례 3. 바닥 조명과 책상 조명의 혼동 — Transformer에서 더 많음
`look_at_obj_in_light` · trial_T20190908_044113_026049
 
| # | 지시문 | 정답 | A | B | C |
|---|---|---|---|---|---|
| 2 | Go to the lamp to your left, in the corner of the room. | GotoLocation_floorlamp | ✓ | GotoLocation_desklamp | GotoLocation_desklamp |
| 3 | Turn on the lamp. | ToggleObject_floorlamp | ✓ | ToggleObject_desklamp | ToggleObject_desklamp |
 
**원인**: 지시문은 "lamp"라고만 하고 종류를 말하지 않음. "in the corner"가 유일한 단서. B, C는 두 단계를 desklamp로 **일관되게** 틀림. 디코더가 앞 행동과 맞추려는 성향 때문에 한 번의 선택이 뒤 단계까지 이어진 것으로 보임. look_at_obj 과제에서 desklamp가 더 흔해서(train 빈도) 그쪽으로 기운 것으로 추정. 이 유형은 지시문만으로는 확실히 구분할 수 없고 시각 정보가 있어야 해결 가능함.
 
### 사례 4. 작업자가 물체를 다르게 묘사함 — Transformer는 문장에 끌려감
`look_at_obj_in_light` · trial_T20190908_222951_616606
 
| # | 지시문 | 정답 | A | B | C |
|---|---|---|---|---|---|
| 0 | Turn around and walk to the right then turn left and walk to the desk. | GotoLocation_desk | ✓ | GotoLocation_box | GotoLocation_box |
| 1 | Pick up the metal box that is on top of the desk. | PickupObject_alarmclock | ✓ | PickupObject_box | PickupObject_box |
 
**원인**: 작업자가 alarmclock을 "metal box"라고 묘사. B, C는 "box"를 그대로 따라 `PickupObject_box`를 예측했고, 더 나아가 **앞 단계까지** `GotoLocation_box`로 바꿈. "box를 집으려면 box로 간다"는 train의 패턴(look_at 과제에서 물체로 바로 이동하는 경우)을 시퀀스 전체에 적용한 것으로 보임. HMM은 맞혔지만, 어떤 단어의 방출확률이 alarmclock 쪽으로 작용했는지는 확인하지 않음.
 
### 사례 5. 지시문과 정답 라벨의 물체 이름이 다름 (데이터 노이즈)
`pick_and_place_with_movable_recep` · trial_T20190908_112034_166152
 
| # | 지시문 | 정답 | A | B | C |
|---|---|---|---|---|---|
| 3 | Place fork in green *mug* in front part of sink. | PutObject_fork_cup | PutObject_butterknife_cup | PutObject_fork_mug | PutObject_fork_mug |
| 6 | Put *mug* and fork on counter in front of bread. | PutObject_cup_countertop | PutObject_mug_countertop | PutObject_mug_countertop | PutObject_mug_countertop |
 
(기울임은 미등록어가 아니라 정답과 다른 물체 이름)
 
**원인**: 지시문은 "mug"라고 하지만 시뮬레이터의 실제 물체는 `cup`. 세 모델 모두 문장대로 mug를 예측했으므로 모델 오류라기보다 **주석과 라벨의 불일치**. 지시문만 보는 모델로는 해결할 수 없음.
 
### 사례 6. 문장과 정답이 한 칸 밀림 — HMM만 문장을 따라가서 오답 처리
`pick_heat_then_place_in_recep` · trial_T20190908_025158_582174
 
| # | 지시문 | 정답 | A | B | C |
|---|---|---|---|---|---|
| 2 | place it to the front of the counter | GotoLocation_countertop | PutObject_potato_countertop | ✓ | ✓ |
| 3 | pick up the knife with the yellow handle | PutObject_bread_countertop | PickupObject_knife | ✓ | ✓ |
| 4 | cut the bread into several slices | PickupObject_knife | SliceObject_bread | ✓ | PickupObject_butterknife |
| 5 | continue cutting the bread | SliceObject_bread | GotoLocation_countertop | ✓ | ✓ |
 
**원인**: 2~5번 단계에서 정답 라벨이 문장보다 한 칸씩 밀려 있음("pick up the knife"의 정답이 `PutObject_bread`). 전처리는 문장 수와 행동 수가 같은지만 확인하므로 이런 샘플이 걸러지지 않았음. HMM은 문장을 그대로 해석해서(3번: knife 집기, 4번: 자르기) 사람이 보기에는 더 맞는 답을 냈지만 오답 처리됨. B는 밀린 라벨을 모두, C는 4번을 제외하고 맞힘.
 
이것을 Transformer가 **라벨 노이즈에 강하다고 해석할 수는 없음.** 밀린 라벨은 문장과는 맞지 않지만, 행동 순서 자체는 이 과제 유형의 전형적인 순서. B, C는 문장보다 이 전형적 순서를 따라 생성했고, 그 결과가 정답과 일치한 것으로 보임. 같은 성향이 사례 9, 10에서는 오류의 원인이 됨.
 
### 사례 7. test에만 있는 행동 조합 (원리상 맞힐 수 없음)
`pick_and_place_simple` · trial_T20190907_074524_006355
 
| # | 지시문 | 정답 | A | B | C |
|---|---|---|---|---|---|
| 3 | Open the small white safe, place the watch inside, then close the safe door. | PutObject_watch_safe | PutObject_cd_safe | PutObject_keychain_safe | PutObject_watch_coffeetable |
 
**원인**: `PutObject_watch_safe`는 train에 한 번도 나오지 않은 조합이라 행동 어휘에 없음. 행동을 "동사_물체_장소" 하나의 토큰으로 만들었기 때문에, 각각(watch, safe)은 알아도 조합을 출력할 수 없음. A, B는 장소(safe)를 지키고 물체를 바꿨고, C는 물체(watch)를 지키고 장소를 바꿈. test 샘플의 3.68%(30개)가 이런 경우. 동사와 인자를 나눠 예측하는 구조로 바꾸면 해결할 수 있음.
 
### 사례 8. 미등록어 문장에서 B, C만 맞힌 사례 — 전체로는 차이 불분명
`look_at_obj_in_light` · trial_T20190908_222917_366542
 
| # | 지시문 | 정답 | A | B | C |
|---|---|---|---|---|---|
| 1 | Grab the **canteen** off of the desk | PickupObject_alarmclock | PickupObject_book | ✓ | ✓ |
 
**원인**: "canteen"은 train 어휘에 없어 `<unk>`가 되고, 문장에서 물체를 알려 주는 단어가 사라짐. HMM은 남은 단어(grab, desk)로 책상 위 흔한 물체인 book을 고름. B, C는 맞혔는데, 과제 유형(look_at_obj: 책상 위 물체를 들고 desklamp를 켬)과 뒤 단계 정보를 함께 본 결과로 보임. 작업자가 alarmclock을 "canteen"이라고 부른 것 자체는 사례 4와 같은 묘사 불일치.
 
다만 이 사례를 "Transformer가 미등록어에 강하다"로 일반화할 수는 없음. 미등록어 포함 문장 전체의 정확도는 A 63.6%, B 59.1%, C 65.9%로 B가 오히려 가장 낮음. n=44라서 문장 1개가 약 2.3%p이므로, 세 모델의 차이는 1~3문장 수준.
 
### 사례 9. B가 전형적 행동을 끼워 넣고 오류가 뒤로 번짐 — C는 정답
`pick_and_place_with_movable_recep` · trial_T20190909_025308_903206
 
| # | 지시문 | 정답 | A | B | C |
|---|---|---|---|---|---|
| 1 | take out the green cup | PickupObject_cup | HeatObject_cup | ✓ | ✓ |
| 3 | put the cup in the sink | PutObject_cup_sinkbasin | ✓ | CleanObject_cup | ✓ |
| 4 | pick up the knife from the sink on left | PickupObject_butterknife | ✓ | GotoLocation_countertop | ✓ |
| 5 | put the knife back in the sink on the right | PutObject_butterknife_cup | ✓ | PickupObject_butterknife | ✓ |
 
**원인**: train에는 "컵을 싱크대에 넣는다 → 씻는다"(pick_clean 과제)는 순서가 많음. B는 이 전형적인 패턴을 따라 `CleanObject_cup`을 넣었고, 그 뒤 4, 5번 단계가 **한 칸씩 밀려** 연속으로 틀림. B는 추론할 때 자기가 낸 행동을 다음 입력으로 쓰므로, 한 번의 오류가 뒤로 전파된 것으로 보임. C는 이 샘플에서 `CleanObject`를 넣지 않았고 뒤 단계도 맞춤. 행동 4개를 한 번에 예측해서 자기 예측에 덜 의존하기 때문일 수 있지만, 확인하지는 않음. 정답 이력을 넣고 예측(teacher forcing)한 결과와 비교하면 오류 전파 여부를 직접 확인할 수 있음.
 
1번 단계의 HMM 오류(`HeatObject_cup`)는 문장에 데우기 단서가 없는데도 나왔음. 직전 행동이 `GotoLocation_microwave`라서, train에서 흔한 "전자레인지로 이동 → 데우기" 전이확률이 크게 작용한 것으로 보임.
 
### 사례 10. 비전형적인 시퀀스에서 Transformer가 문장 대신 전형적 순서를 따름 — 이 샘플에서는 HMM이 더 나음
`pick_two_obj_and_place` · trial_T20190907_061347_004735
 
| # | 지시문 | 정답 | A | B | C |
|---|---|---|---|---|---|
| 1 | Pick up the green up inside the sink on the right side. | PickupObject_apple | PickupObject_dishsponge | PickupObject_butterknife | ✓ |
| 3 | Put the apple down in front of the salt shaker. | PutObject_apple_countertop | PutObject_knife_countertop | SliceObject_apple | ✓ |
| 4 | Look down towards the edge of the counter. | GotoLocation_countertop | ✓ | ✓ | PickupObject_butterknife |
| 5 | Pick up the knife from the edge of the counter. | PickupObject_butterknife | ✓ | PutObject_butterknife_countertop | SliceObject_apple |
| 7 | Cut the apple on the counter with the knife. | SliceObject_apple | ✓ | PickupObject_apple | PickupObject_apple |
| 9 | Cut the apple that is inside of the sink. | SliceObject_apple | ✓ | CleanObject_apple | CleanObject_apple |
 
같은 시연에 달린 주석 4개(14단계)의 틀린 단계 수:
 
| 주석 | A | B | C |
|---|---|---|---|
| 1 | 5 | 10 | 10 |
| 2 (위 표) | 6 | 12 | 11 |
| 3 | 4 | 10 | 10 |
| 4 | 6 | 10 | 10 |
 
**원인**: 위 표의 1번 문장은 오타("green up")로 apple이라는 단어가 없음. B는 칼 집기로 시작한 뒤 자르기 과제의 전형적인 순서(칼 집기 → 사과로 이동 → 자르기 → 칼 내려놓기 → 사과 집기)를 이어 감. 3, 5, 7번 문장은 동사와 물체가 분명하고 모두 어휘에 있는데도, B는 문장과 다른 행동을 냄. C는 1~3번은 맞혔지만, 4번에서 칼 집기를 앞당긴 뒤 같은 방식으로 어긋남.
 
오타는 주원인이 아님. 같은 시연의 다른 주석 3개는 apple을 명시하는데도("Take the apple on the right from the sink" 등) B, C 모두 14단계 중 10개를 틀림. 그보다는 **정답 시퀀스 자체가 비전형적인 것**이 원인으로 보임. pick_two 과제인데 자르기가 두 번 나오고, "Turn around and face the sink"의 정답이 `GotoLocation_apple`이다. 9번 "Cut the apple that is inside of the sink"를 B, C 모두 `CleanObject_apple`로 예측한 것은 사례 9의 "싱크대 → 씻기" 패턴과 같음.
 
HMM은 직전 행동 하나만 보기 때문에 문장 단어에 더 의존했고, 이 샘플에서는 그것이 유리했음(4~9번 연속 정답). 사례 9와 같이, 오류 전파 여부는 teacher forcing 비교로 확인할 수 있지만 수행하지 않음.

---
 
## 3. 정리
 
1. **HMM의 주된 약점은 장거리 의존성** (사례 1, 2). 직전 행동만 보기 때문에 앞에서 집은 물체를 기억하지 못하고, Pickup/Put 불일치가 30.5%. Transformer는 이 비율을 1.5~3.8%로 줄였고, 시퀀스 완전일치가 34.9% → 59.5%로 오른 주된 이유로 보임.
2. **Transformer는 과제 유형의 전형적 순서를 강하게 따름** (사례 3, 4, 6, 9, 10). 이 성향 때문에 문장과 라벨이 밀린 샘플에서 결과적으로 정답과 일치하기도 하지만(사례 6), 이는 노이즈에 강한 것이 아니라 문장을 덜 본 결과. 같은 성향으로 문장과 다른 전형적 행동을 끼워 넣거나(사례 9), 비전형적인 시퀀스에서 명확한 문장을 무시하고 크게 어긋남(사례 10). 사례 10에서는 HMM이 B, C보다 덜 틀렸음. 동사 오류 비율이 HMM 8.4%에서 20% 안팎으로 늘어난 것도 같은 경향으로 보임.
3. **지시문만으로는 해결할 수 없는 오류가 남음** (사례 3, 5, 7). 조명 종류, 작업자의 물체 묘사 불일치, train에 없는 행동 조합은 모델 구조와 관계없이 세 모델 모두에 영향을 줌. 시각 정보나 행동을 동사/인자로 나누는 출력 구조가 필요.
4. **chunk 크기(B vs C)의 효과는 뚜렷하지 않음.** 싱크대에 놓기 → 씻기 오류는 B 7회, C 0회였지만(사례 9), 사례 10에서는 C도 싱크대의 사과를 씻기로 예측함. 전체 단계 정확도 차이는 0.36%p이고, McNemar 검정에서도 유의하지 않음(샘플 단위 p = 1.00, 단계 단위 p = 0.44).
5. **미등록어**: 미등록어 포함 문장 정확도는 A 63.6%, B 59.1%, C 65.9%(n=44)로, 모델 간 차이를 결론 내릴 수 없음(사례 8).
6. **데이터 노이즈**: 문장과 라벨이 밀리거나(사례 6), 물체 이름이 다르거나(사례 5), 지시문에 오타가 있거나 정답 시퀀스가 비전형적인(사례 10) 샘플이 존재. 이런 샘플의 비율은 정량적으로 확인하지 않았음.
 
 ## 4. 직접 만든 새 입력 5개. 

파일: `data/new_inputs.txt`

| # | 목적 | 지시문 |
|---|---|---|
| 1 | 흔한 표현 (기준) | Turn around and walk to the fridge. / Open the fridge and take out the apple. / Turn left and walk to the sink. / Put the apple in the sink. |
| 2 | 미등록어 (**teacup**) | Walk forward to the kitchen counter. / Grab the **teacup** from the counter. / Carry the **teacup** to the cabinet on your right. / Place the **teacup** inside the cabinet. |
| 3 | 경유지와 목적지 (사례 2) | Walk past the counter and keep going until you reach the sink. / Pick up the cup from the sink. / Turn around and walk to the dining table. / Put the cup on the dining table. |
| 4 | 장거리 의존성 (사례 1): 물체를 "it"으로만 지칭 | Go to the desk in front of you. / Pick up the pen on the desk. / Turn right and walk to the bed. / Turn left and walk to the shelf next to the window. / Put it on the shelf. |
| 5 | 조명 종류 (사례 3) | Walk to the desk. / Pick up the book from the desk. / Walk to the tall lamp standing in the corner of the room. / Turn on the lamp. |

실행:
```bash
python -m src.predict --model hmm --ckpt outputs/hmm/hmm.npz --input data/new_input.json
python -m src.predict --model transformer --ckpt outputs/transformer/transformer_k1.pt --input data/new_input.json
python -m src.predict --model transformer --ckpt outputs/transformer/transformer_k4.pt --input data/new_input.json
```

### hmm

```
# 1
Input: ['Turn around and walk to the fridge.', 'Open the fridge and take out the apple.', 'Turn left and walk to the sink.', 'Put the apple in the sink.']
Prediction →→ ['GotoLocation_fridge', 'CoolObject_apple', 'GotoLocation_sinkbasin', 'PutObject_apple_sinkbasin']
# 2
Input: ['Walk forward to the kitchen counter.', 'Grab the teacup from the counter.', 'Carry the teacup to the cabinet on your right.', 'Place the teacup inside the cabinet.']
Prediction →→ ['GotoLocation_countertop', 'PickupObject_candle', 'GotoLocation_cabinet', 'PutObject_knife_cabinet']
#3
Input: ['Walk past the counter and keep going until you reach the sink.', 'Pick up the cup from the sink.', 'Turn around and walk to the dining table.', 'Put the cup on the dining table.']
Prediction →→ ['GotoLocation_countertop', 'PickupObject_cup', 'GotoLocation_diningtable', 'PutObject_cup_diningtable']
#4
Input: ['Go to the desk in front of you.', 'Pick up the pen on the desk.', 'Turn right and walk to the bed.', 'Turn left and walk to the shelf next to the window.', 'Put it on the shelf.']
Prediction →→ ['GotoLocation_desk', 'PickupObject_pen', 'GotoLocation_mug', 'GotoLocation_shelf', 'PutObject_mug_shelf']
#5
Input: ['Walk to the desk.', 'Pick up the book from the desk.', 'Walk to the tall lamp standing in the corner of the room.', 'Turn on the lamp.']
Prediction →→ ['GotoLocation_desk', 'PickupObject_pencil', 'GotoLocation_floorlamp', 'ToggleObject_floorlamp']
```

### transformer_chunk_sizn_1

```
#1
Input: ['Turn around and walk to the fridge.', 'Open the fridge and take out the apple.', 'Turn left and walk to the sink.', 'Put the apple in the sink.']
Prediction →→ ['GotoLocation_fridge', 'PickupObject_apple', 'GotoLocation_sinkbasin', 'CleanObject_apple']
#2
Input: ['Walk forward to the kitchen counter.', 'Grab the teacup from the counter.', 'Carry the teacup to the cabinet on your right.', 'Place the teacup inside the cabinet.']
Prediction →→ ['GotoLocation_countertop', 'PickupObject_peppershaker', 'GotoLocation_cabinet', 'PutObject_peppershaker_cabinet']
#3
Input: ['Walk past the counter and keep going until you reach the sink.', 'Pick up the cup from the sink.', 'Turn around and walk to the dining table.', 'Put the cup on the dining table.']
Prediction →→ ['GotoLocation_sinkbasin', 'PickupObject_cup', 'GotoLocation_diningtable', 'PutObject_cup_diningtable']
#4
Input: ['Go to the desk in front of you.', 'Pick up the pen on the desk.', 'Turn right and walk to the bed.', 'Turn left and walk to the shelf next to the window.', 'Put it on the shelf.']
Prediction →→ ['GotoLocation_desk', 'PickupObject_pen', 'GotoLocation_shelf', 'PutObject_pen_shelf', 'GotoLocation_dresser']
#5
Input: ['Walk to the desk.', 'Pick up the book from the desk.', 'Walk to the tall lamp standing in the corner of the room.', 'Turn on the lamp.']
Prediction →→ ['GotoLocation_desk', 'PickupObject_book', 'GotoLocation_desklamp', 'ToggleObject_desklamp']
```

### transformer_chunk_size_4

```
# 1
Input: ['Turn around and walk to the fridge.', 'Open the fridge and take out the apple.', 'Turn left and walk to the sink.', 'Put the apple in the sink.']
Prediction →→ ['GotoLocation_fridge', 'PickupObject_apple', 'GotoLocation_sinkbasin', 'CleanObject_apple']
# 2
Input: ['Walk forward to the kitchen counter.', 'Grab the teacup from the counter.', 'Carry the teacup to the cabinet on your right.', 'Place the teacup inside the cabinet.']
Prediction →→ ['GotoLocation_countertop', 'PickupObject_candle', 'GotoLocation_shelf', 'ToggleObject_floorlamp']
# 3
Input: ['Walk past the counter and keep going until you reach the sink.', 'Pick up the cup from the sink.', 'Turn around and walk to the dining table.', 'Put the cup on the dining table.']
Prediction →→ ['GotoLocation_countertop', 'PickupObject_cup', 'GotoLocation_diningtable', 'PutObject_glassbottle_diningtable']
# 4
Input: ['Go to the desk in front of you.', 'Pick up the pen on the desk.', 'Turn right and walk to the bed.', 'Turn left and walk to the shelf next to the window.', 'Put it on the shelf.']
Prediction →→ ['GotoLocation_desk', 'PickupObject_pen', 'GotoLocation_shelf', 'PutObject_pen_shelf', 'GotoLocation_desk']
# 5
Input: ['Walk to the desk.', 'Pick up the book from the desk.', 'Walk to the tall lamp standing in the corner of the room.', 'Turn on the lamp.']
Prediction →→ ['GotoLocation_desk', 'PickupObject_book', 'GotoLocation_desklamp', 'ToggleObject_desklamp']
```