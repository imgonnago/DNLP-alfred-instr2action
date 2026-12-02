# DNLP alfred-instr2action
**자연어 지시문 기반 로봇 행동 계획 생성: HMM과 Transformer, Action Chunking 비교**

※실제 로봇이나 시뮬레이터를 사용하지 않고, 고수준 계획만 offline으로 평가하여 **로봇 행동 계획** 생성

## Dataset
**사용 데이터셋** : [ALFRAD](https://github.com/askforalfred/alfred/tree/master/data)(Lite 35MB):

```
$ cd $ALFRED_ROOT/data
$ sh download_data.sh json
```
본 프로젝트에서는 **지시문**과 **행동 시퀀스**만 사용.

## Vocabulary
vocab은 HMM의 모델 구성이 **상태 집합**과 **관측 집합**으로 나뉘어 있어, actions voacb, words vocab 두 가지로 구성함.
> vocab_result.txt 파일 참고

### 1. vocab 구성
 - **words vocab (vocab_words.json)**

|min_freq|special|size|
|--------|--------|----|
| 3 |`<pad>`, `<unk>`, `<sep>`| 1222|

 - **action vocab (vocab_actions.json)**

|min_freq|special|size|
|--------|--------|----|
| 1 |`<pad>`, `<unk>`, `<bos>`, `<eos>`| 606|


### 2. 전처리
#### data split
- **train : 21004**
- **valid : 820**
- **test : 815**

 - **토큰화**는 **word base tokenization**을 사용하여 단어 단위로 토큰화함.

 - **최소 빈도**는 **word vocab**은 **3**, **action vocab**은 **1**로 설정함. action은 1번만 나와도 사용되는 토큰으로 인정해야 하기 때문에 oov 처리를 하는것이 맞지 않음.

 - **어휘 크기**는 **word vocab : 1222, action vocab : 606** 구성되었음. 

 - **UNK처리**는 train에서 빈도 3 미만인 단어를 word vocab에서 제외하였고, 인코딩 시 어휘에 없는 모든 토큰을 `<unk>`(ID 1)로 대체했다. HMM은 `<unk>`을 학습하여 P(`<unk>`|행동)을 추정할 수 있음. Transformer는 `<unk>` 임베딩을 학습하여 사용한다. action vocab에서는 최소 빈도 1로 train의 모든 행동을 포함하였고, train에 없는 행동이 정답일 경우 `<unk>`처리된다. 

#### Example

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

#### OOV Rate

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

