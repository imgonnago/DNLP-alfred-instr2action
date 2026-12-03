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

- **train : 21004**
- **valid : 820**
- **test : 815**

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
python -m src.train --model transformer --chunk_size 1 --epochs 40 --epochs 0.0001 > transformer_train_result_b.txt

# C: Transformer (chunk_size = 4, 그 외 설정은 B와 동일)
python -m src.train --model transformer --chunk_size 4 --epochs 40 --epochs 0.0001 > transformer_train_result_c.txt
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
