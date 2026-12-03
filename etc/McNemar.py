"""A/B/C 쌍별 McNemar 검정 (같은 test 샘플에서의 정답 여부 비교)"""
import json, math
R = ""  # 저장소 루트에서 실행: python -m src.mcnemar
L=lambda p:[json.loads(l) for l in open(R+p, encoding="utf-8")]
M={"A":L("outputs/hmm/test_preds.jsonl"),"B":L("outputs/transformer/test_preds_k1.jsonl"),"C":L("outputs/transformer/test_preds_k4.jsonl")}

def exact_p(b, c):
    """양측 정확 McNemar: 불일치 n=b+c에서 Binomial(n, 0.5)"""
    n, k = b + c, min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)

def chi2_cc(b, c):
    """연속성 보정 카이제곱 (자유도 1)"""
    if b + c == 0: return 0.0, 1.0
    x = (abs(b - c) - 1) ** 2 / (b + c)
    return x, math.erfc(math.sqrt(x / 2))

def table(x, y, level):
    if level == "sample":
        ox = [r["n_wrong"] == 0 for r in M[x]]; oy = [r["n_wrong"] == 0 for r in M[y]]
    else:
        ox = [p == g for r in M[x] for p, g in zip(r["pred"], r["gold"])]
        oy = [p == g for r in M[y] for p, g in zip(r["pred"], r["gold"])]
    both = sum(a and b for a, b in zip(ox, oy)); none = sum((not a) and (not b) for a, b in zip(ox, oy))
    xo = sum(a and not b for a, b in zip(ox, oy)); yo = sum(b and not a for a, b in zip(ox, oy))
    return both, xo, yo, none, len(ox)

for level, name in [("sample", "시퀀스 완전일치 (샘플 815개)"), ("step", "행동 정확도 (단계 5,068개)")]:
    print(f"\n== {name}")
    print(f"{'비교':6} {'둘다O':>6} {'앞만O':>6} {'뒤만O':>6} {'둘다X':>6}  {'chi2':>7} {'p(chi2)':>10} {'p(exact)':>10}")
    for x, y in [("A","B"),("A","C"),("B","C")]:
        both, xo, yo, none, n = table(x, y, level)
        chi, pc = chi2_cc(xo, yo); pe = exact_p(xo, yo)
        print(f"{x} vs {y}  {both:6d} {xo:6d} {yo:6d} {none:6d}  {chi:7.2f} {pc:10.2e} {pe:10.2e}")