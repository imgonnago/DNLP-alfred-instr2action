# changes.md

## 1. 직접 구현·수정한 부분
| 파일 | 내용 | 비고 |
|---|---|---|
| src/data_processing.py | ALFRED json에서 지시문·행동 추출, 빈 문장/불일치/중복 제거, 분할별 리포트 | 직접 구현 |
| src/make_vocab.py | 정규식 토큰화, train 빈도 기반 어휘, 특수 토큰 prepend, vocab json 저장 | 직접 구현, AI 리뷰 |
| src/vocab_state.py | valid/test 미등록어 비율, 문장→토큰→ID 예시 | 직접 구현, AI 리뷰 |
| src/models/HMM.py | ... | AI 예시 코드를 바탕으로 수정: (수정 내용) |
| ... | | |

## 2. 참고한 외부 코드·자료
- ALFRED 데이터셋 및 다운로드 스크립트: https://github.com/askforalfred/alfred
- Rabiner (1989), A Tutorial on Hidden Markov Models — Viterbi 표기
- (Transformer 구현 시 참고한 자료 추가)

## 3. AI 사용 내역
- 도구: Claude (Anthropic)
- 용도:
  - 설계 검토: 과제 정의(입력=단계 지시문), 특수 토큰 구성, HMM 스무딩 범위
  - 코드 리뷰: make_vocab.py, vocab_state.py의 버그 지적
  - 예시 코드 작성: HMM(count/smooth/viterbi), evaluate, train_hmm, baseline
  - 개념 설명: Viterbi, numpy axis/브로드캐스팅
- AI가 작성한 코드는 직접 읽고 실행해 확인했으며, 수정한 부분은 1번 표에 기록

## 4. 팀원별 역할
| 이름 | 역할 |
|---|---|
| | |