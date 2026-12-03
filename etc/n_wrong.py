import json
rows = [json.loads(l) for l in open("outputs/transformer/test_preds_k4.jsonl", encoding="utf-8")]
wrong = sorted([r for r in rows if r["n_wrong"] >= 1], key=lambda r: -r["n_wrong"])
print(len(wrong))
for r in wrong[:10]:
    print(r["task_id"], "|", r["task_type"], r["n_wrong"])
    for s, g, p in zip(r["steps"], r["gold"], r["pred"]):
        print("  ", "O" if g == p else "X", g, "|", p, "|", s[:500])