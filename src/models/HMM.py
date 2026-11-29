import json
import yaml
import numpy as np
from src.make_vocab import load_vocab, load_data, encode, decode, tokenize
from src.utils import load_config

class HMM():
    def __init__(self, k : float = 0.1):
        cfg = load_config()
        # word vocab load (itos, stoi)
        self.words_itos, self.words_stoi = load_vocab("words")
        # action voab load
        self.actions_itos, self.actions_stoi = load_vocab("actions")
        # observation size(words)
        self.obs_size = len(self.words_itos)
        # state size(actions)
        self.state_size = len(self.actions_itos)
        # variation of smoothing 
        self.k = k
        # special tokens size
        special_size = len(cfg["tokens"]["actions_special"])
        # 특수 토큰 4개를 제외하고 4 ~ state size 까지 array 생성
        self.real_states = np.arange(special_size, self.state_size)
        # stoi로 단어 조회해서 해당 토큰 ID 추출
        excluded = [self.words_stoi["<pad>"], self.words_stoi["<sep>"]]
        # 1행렬을 obs(문장) size로 구성
        mask = np.ones(self.obs_size, dtype=bool)
        # 앞서 추출한 특수토큰 ID를 False로 안 쓰는 처리
        mask[excluded] = False
        # where은 Ture인 인덱스 반환 
        self.obs_cols = np.where(mask)[0]

    # 데이터에서 액션과 문장을 인코딩하여 토큰 ID로 반환
    def prepare(self, line):
        actions = encode(line["actions"], self.actions_stoi)
        steps = [encode(tokenize(s), self.words_stoi) for s in line["steps"]]
        return actions, steps

    def count(self, data):
        # 초기 상태 확률 영벡터
        self.pi_count = np.zeros((self.state_size))
        # 상태 확률 영행렬 (STATE_SIZE X STATE_SIZE) -> 정사각행렬
        self.A_count = np.zeros((self.state_size, self.state_size))
        # 방출 활률 영행렬 (STATE_SIZE X OBSERVATION_SIZE) -> 직사각행렬
        self.B_count = np.zeros((self.state_size, self.obs_size))

        for actions, steps in data:
            # action 시퀀스에서 초기 action이 나온 횟수 +1
            self.pi_count[actions[0]] += 1
            for t in range(1, len(actions)):
                # 상태 전이 확률 계산. 이전 상태 -> 다음 상태 횟수 +1
                self.A_count[actions[t - 1], actions[t]] += 1
            for a, sent in zip(actions, steps):
                for w in sent:
                    # action이 나왔을 때 나온 문장 횟수 +1
                    self.B_count[a, w] += 1

    # smoothing 함수 
    def smooth(self):
        # variation of smoothing
        k = self.k
        rs = self.real_states
        oc = self.obs_cols
        # 제외한 특수토큰 외 모든 행렬에 +k한 뒤, 전체 pi의 합으로 나눠 확률화 
        pi = np.zeros(self.state_size)
        pi[rs] = self.pi_count[rs] + k
        pi /= pi.sum()

        # A_count에 +k를 한 뒤, A에 전체를 sub의 합으로 나눠 확률화
        A = np.zeros((self.state_size, self.state_size))
        sub = self.A_count[np.ix_(rs,rs)] + k
        A[np.ix_(rs, rs)] = sub / sub.sum(axis=1, keepdims=True) 

        # A와 같음
        B = np.zeros((self.state_size, self.obs_size))
        sub = self.B_count[np.ix_(rs, oc)] + k
        B[np.ix_(rs,oc)] = sub / sub.sum(axis=1, keepdims=True)

        # log를 씌워 값이 커지는것을 방지 
        self.log_pi = np.log(pi)
        self.log_state = np.log(A)
        self.log_obs = np.log(B)

    def fit(self, data):
        self.count(data)
        self.smooth()

    # 초기 상태 확률, 상태 전이 확률, 방출 확률의 합을 총 단어 개수로 나눔
    def NLL(self, data):
        total, n_words = 0.0, 0
        for actions, steps in data:
            total += self.log_pi[actions[0]]
            for t in range(1, len(actions)):
                total += self.log_state[actions[t - 1], actions[t]]
            for a, sent in zip(actions, steps):
                total += self.log_obs[a, sent].sum()
                n_words += len(sent)
        return -total / n_words

    # viterbi algorithm
    def viterbi(self, steps):
        # (문장수 X 행동수)
        T, S = len(steps), self.state_size
        # 데이터에서 나온 문장의 단어에 대한 행동(열) 확률의 합. 방출 확률 행렬에서 값을 가져옴
        # 단어 마다 606개의 행동 확률의 합으로 이루어짐.
        # ex) 한 문자에 단어 3개 [(단어에 대한 606개 행동 확률합) x (단어에 대한 606개 행동 확률합) x (단어에 대한 606개 행동 확률합)]
        emit = np.array([self.log_obs[:, sent].sum(axis=1) for sent in steps])
        # (샘플 하나당 문장 수 X 상태 행렬 사이즈)
        delta = np.empty((T, S)) # np.empty는 행렬안에 쓰레기값 저장
        back = np.zeros((T, S), dtype=int)

        # 초기 확률 벡터에 초기 행동에 대한 문장 방출 확률을 더함(log여서 곱하기).
        # 한마디로 초기 확률에 방출 확률을 곱하는 것
        delta[0] = self.log_pi + emit[0]
        # 두번째 문장부터 마지막 문장까지 
        for t in range(1, T):
            # delta[t - 1][:, None]으로 뒤에 축을 추가 -> 세로 벡터가 됨.
            # 시점 T-1(행) 마다 상태 전이 확률을 더함 
            # -> 시점 t-1의 상태 확률과 상태 전의 확률을 더해서 시점 t의 상태 확률값을 계산
            score = delta[t - 1][:, None] + self.log_state
            # 다음 행동 j마다, 가장 점수가 높은 이전 행동 i의 인덱스 (역추적용)
            back[t] = score.argmax(axis=0)
            # 다음 행동 j마다 최고 점수 + t번째 문장의 방출 점수 
            delta[t] = score.max(axis=0) + emit[t]

        path = [int(delta[-1].argmax())]
        for t in range(T - 1, 0, -1):
            path.append(int(back[t, path[-1]]))
        path.reverse()
        return path

    def predict(self, sentence):
        steps = [encode(tokenize(s), self.words_stoi) for s in sentence]
        return decode(self.viterbi(steps), self.actions_itos)

    def save(self, path):
        np.savez(path, k = self.k, pi_count = self.pi_count,
                A_count = self.A_count, B_count = self.B_count)

    @classmethod
    def load(cls, path):
        ckpt = np.load(path)
        model = cls(k = float(ckpt["k"]))
        model.pi_count, model.A_count, model.B_count = ckpt["pi_count"], ckpt["A_count"], ckpt["B_count"]
        model.smooth()
        return model