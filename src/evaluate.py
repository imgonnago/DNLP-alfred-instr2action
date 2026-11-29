def evaluate(predict_fn, data, unk_word_id):
    step_correct = 0
    step_total=0
    oov_correct = 0
    oov_total = 0
    seq_correct = 0
    predictions = []
    # gold는 actoins, steps는 sentence
    for gold, steps in data:
        # sentence로 행동 예측 -> viterbi algorithm 사용
        pred = predict_fn(steps)
        predictions.append(pred)
        # gold와 예측 행동 시퀀스가 같으면 +1
        seq_correct += (pred == gold) # Ture와 Flase로 반환됨
        for p, g, sent in zip(pred, gold, steps):
            # 예측 행동과 정답이 같으면 +1
            step_correct += (p == g)
            step_total += 1
            # 문장에 <unk>이 있는 것만
            if unk_word_id in sent:
                # unk 예측과 정답이 맞으면 +1
                oov_correct += (p == g)
                oov_total += 1

    return{
        "step_acc": step_correct / step_total,
        "seq_exact": seq_correct / len(data),
        "oov_sent_acc": oov_correct / oov_total if oov_total else None,
        "oov_sent_n": oov_total,
    }, predictions
