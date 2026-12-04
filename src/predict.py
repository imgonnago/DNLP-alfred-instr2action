import argparse
import json
import torch

from src.models.HMM import HMM
from src.models.transformer import transformer
from src.vocab.make_vocab import load_data, to_ids
from src.evaluate import evaluate, save_predictions

def load_model(name, ckpt):
    if name == "hmm":
        return HMM.load(ckpt)
    if name == "transformer":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        return transformer.load(ckpt).to(device)

def run_evaluation(model, name, split, save_path, metrics_path=None):
    raw = load_data(split)
    data = to_ids(raw, model.words_stoi, model.actions_stoi)
    unk = model.words_stoi["<unk>"]

    if name == "hmm":
        metrics, predictions = evaluate(model.viterbi, data, unk)
    elif name == "transformer":
        metrics, predictions = evaluate(model.predict_ids, data, unk)
        
    print(f"Evaluation on {split} set:")
    print(f"Step Accuracy: {metrics['step_acc']:.4f}")
    print(f"Sequence Exact Match: {metrics['seq_exact']:.4f}")
    if metrics['oov_sent_acc'] is not None:
        print(f"OOV Sentence Accuracy: {metrics['oov_sent_acc']:.4f}")
    if save_path:
        save_predictions(save_path, raw, predictions, model.actions_itos)
        print(f"saved: {save_path}")
    if metrics_path:
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

def run_inputs(model, path):
    with open(path, encoding="utf-8") as f:
        examples = json.load(f)
    for sentenes in examples:
        print("Input:", sentenes)
        print("Prediction →→", model.predict(sentenes))
        print("\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["hmm", "transformer"], help="Model type to evaluate")
    parser.add_argument("--ckpt", required=True, help="Path to the model checkpoint")
    parser.add_argument("--split", choices=["train", "valid", "test"], help="Dataset split to evaluate on")
    parser.add_argument("--input", help="Path to input JSON file for predictions")
    parser.add_argument("--save_preds", help="예측 결과 저장 경로 (jsonl)")
    parser.add_argument("--save_metrics", help="test 지표 저장 경로 (json)")
    args = parser.parse_args()

    model = load_model(args.model, args.ckpt)
    if args.split:
        run_evaluation(model, args.model, args.split, args.save_preds, args.save_metrics)
    if args.input:
        run_inputs(model, args.input)

if __name__ == "__main__":
    main()
