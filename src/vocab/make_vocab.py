from collections import Counter
import re
import json
from src.utils import resolve, load_config

def tokenize(text):
    return re.findall(r"[a-z]+|\d+", text.lower())

def load_data(split="train"):
    cfg = load_config()
    path = resolve(cfg["paths"]["processed_dir"]) / f"{split}.jsonl"
    with open(path, encoding="utf-8") as f:
        samples = [json.loads(line) for line in f]
    print(split, len(samples))
    return samples

# vocab을 가져와서 stoi를 만들고, itos 반환
def load_vocab(vocab_type=None):
    cfg = load_config()
    path = resolve(cfg["paths"]["vocab_dir"]) / f"vocab_{vocab_type}.json"
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    itos = obj["itos"]
    return itos, build_stoi(itos)

# 데이터에서 액션과 문장을 인코딩하여 토큰 ID로 반환
def prepare(line, words_stoi, actions_stoi):
    actions = encode(line["actions"], actions_stoi)
    steps = [encode(tokenize(s), words_stoi) for s in line["steps"]]
    return actions, steps

# 초기 vocab을 만들 때 base.yaml 파일에 special tokens을 단어와 액션별로 가져와서 vocab의 맨 앞에 추가
def prepend_special_tokens(vocab, vocab_type ="words"):
    cfg = load_config()
    word_speccial = cfg["tokens"]["words_special"]
    action_special = cfg["tokens"]["actions_special"]

    if vocab_type == "words":
        itos = word_speccial + vocab
        print("\n")
        print("[added word special token!]")
    elif vocab_type == "actions":
        itos = action_special + vocab
        print("\n")
        print("[added action special token!]")
    return itos

# vocab의 stoi를 만듦
def build_stoi(vocab):
    stoi = {s : i for i, s in enumerate(vocab)}
    return stoi

# vocab의 itos를 만듦
def build_itos(stoi):
    itos = {i : s for i, s in enumerate(stoi)}
    return itos

# 토큰화한 단어를 인덱스로 반환
def encode(tokens, stoi):
    unk = stoi["<unk>"]
    return [stoi.get(t, unk) for t in tokens]

# 인덱스를 단어로 반환
def decode(ids, itos):
    return [itos[i] for i in ids]

def to_ids(raw, words_stoi, actions_stoi):
    return [
        (encode(line["actions"], actions_stoi),
         [encode(tokenize(s), words_stoi) for s in line["steps"]])
        for line in raw
    ]

# 
def save_vocab(vocab_type="words", min_freq = None, specials=None, itos=None):
    cfg = load_config()
    VOCAB_DIR = resolve(cfg["paths"]["vocab_dir"])
    # vocab dir이 없으면 만듦
    VOCAB_DIR.mkdir(parents=True, exist_ok=True)
    # vocab을 최소빈도, 특수 토큰, 사이즈, itos 스키마로 저장
    obj = {"min_freq": min_freq, "specials": specials, "size": len(itos), "itos": itos}
    # vocab type에 따라 저장   
    if vocab_type == "words":
        with open( VOCAB_DIR / "vocab_words.json", "w",  encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        print(f"words vocab 생성 완료: {VOCAB_DIR / 'vocab_words.json'}")
    elif vocab_type == "actions":
        with open( VOCAB_DIR / "vocab_actions.json", "w",  encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        print(f"actoins vocab 생성 완료: {VOCAB_DIR / 'vocab_actions.json'}")


def main() -> None:
    cfg = load_config()
    VOCAB_DIR = resolve(cfg["paths"]["vocab_dir"])
    VOCAB_DIR.mkdir(parents=True, exist_ok=True)
    words_specials = cfg["tokens"]["words_special"]
    words_min_freq = cfg["tokens"]["words_min_freq"]
    action_specials = cfg["tokens"]["actions_special"]
    action_min_freq = cfg["tokens"]["actions_min_freq"]
    data = load_data()
    # 각 vocab의 단어 횟수 counter
    words_counter = Counter()
    action_counter = Counter()

    # buiild word vocab
    for line in data:
        for sent in line["steps"]:
            words_counter.update(tokenize(sent))
    # 최소 빈도 이상인 단어만 저장
    words = [w for w, cont in words_counter.items() if cont >= words_min_freq]
    words = sorted(words, key=lambda w: (-words_counter[w], w))
    words_itos = prepend_special_tokens(words, vocab_type="words")
    stoi = build_stoi(words_itos)
    save_vocab("words", words_min_freq, words_specials, words_itos)

    print("\n")
    print("[word vocab head 10]")
    for w in words[:10]:
        print(w, words_counter[w])
    print("\n")
    print("[word vocab tail 10]")
    for w in words[-10:]:
        print(w, words_counter[w])

    # build action vocab
    for line in data:
        action_counter.update(line["actions"])

    actions = [a for a, cont in action_counter.items() if cont >= action_min_freq]
    actions = sorted(actions, key=lambda a: (-action_counter[a], a))
    action_itos = prepend_special_tokens(actions, vocab_type="actions")
    save_vocab("actions", action_min_freq, action_specials, action_itos)

    print("\n")
    print("[action vocab head 10]")
    for a in actions[:10]:
        print(a, action_counter[a])
    print("\n")
    print("[action vocab tail 10]")
    for a in actions[-10:]:
        print(a, action_counter[a])

    print(f"[words vocab]\n")
    print("words vocab")
    print(f"[min_freq] : {words_min_freq} \n[special] : {words_specials} \n[size] : {len(words_itos)} \n")
    print("actoin vocab")
    print(f"[min_freq] : {action_min_freq} \n[special] : {action_specials} \n[size] : {len(action_itos)}")

if __name__ == "__main__":
    main()
