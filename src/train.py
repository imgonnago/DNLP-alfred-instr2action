import json
import torch
import torch.nn.functional as F
import argparse
from tqdm import tqdm

from torch.utils.data import DataLoader
from src.dataset import ActionDataset, collate, chunk_targets
from src.vocab.make_vocab import load_data, prepare
from src.models.HMM import HMM
from src.models.transformer import transformer
from src.evaluate import evaluate
from src.utils import load_config, resolve, set_seed

def load_splits_data(words_stoi, actions_stoi):
    train = [prepare(l, words_stoi, actions_stoi) for l in load_data("train")]
    valid = [prepare(l, words_stoi, actions_stoi) for l in load_data("valid")]
    test = [prepare(l, words_stoi, actions_stoi) for l in load_data("test")]
    return train, valid, test


def save_result(path, results):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def train_hmm():
    cfg = load_config()
    out_dir = resolve("outputs/hmm")
    out_dir.mkdir(parents = True, exist_ok = True)

    model = HMM()
    train, valid, _ = load_splits_data(model.words_stoi, model.actions_stoi)
    unk = model.words_stoi["<unk>"]

    model.count(train)
    assert model.pi_count.sum() == len(train)

    results = {}
    for k in cfg["hmm"]["k_candidates"]:
        model.k = k
        model.smooth()
        metrics, _ = evaluate(model.viterbi, valid, unk)
        results[k] = metrics
        print(f"k={k:<6} valid {metrics}")

    best_k = max(results, key=lambda k: results[k]["step_acc"])
    model.k = best_k
    model.smooth()
    model.save(out_dir / "hmm.npz")

    print(f"best k={best_k}  valid {results[best_k]}")
    save_result(out_dir / "hmm_valid.json",
            {"valid_by_k": {str(k): v for k, v in results.items()},
            "best_k": best_k,
            "best_valid": results[best_k]})


def train_transformer(chunk_size, epochs, lr):
    cfg = load_config()
    out_dir = resolve("outputs/transformer")
    out_dir.mkdir(parents = True, exist_ok = True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(cfg["seed"])

    model = transformer(chunk_size, epochs, lr).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=model.lr)
    sep = model.words_stoi["<sep>"]
    bos = model.actions_stoi["<bos>"]
    eos = model.actions_stoi["<eos>"]
    max_src_len = cfg["transformer"]["max_src_len"]
    batch_size = cfg["transformer"]["batch_size"]
    train, valid, _ = load_splits_data(model.words_stoi, model.actions_stoi)
    train_ds = ActionDataset(train, sep, bos, eos, max_src_len)
    train_loader = DataLoader(train_ds, batch_size, shuffle=True, collate_fn=collate)
    unk = model.words_stoi["<unk>"]
    best_acc, history = -1.0, []
    losses = []
    
    for epoch in range(model.epochs):
        model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}")
        for src, tgt_in, tgt_out in pbar:
            src, tgt_in, tgt_out = src.to(device), tgt_in.to(device), tgt_out.to(device)
            logits = model(src, tgt_in)
            targets = chunk_targets(tgt_out, model.chunk_size)
            loss = F.cross_entropy(logits.reshape(-1, model.n_actions),
                                   targets.reshape(-1),
                                   ignore_index=0)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.3f}")

        avg_loss = total_loss / len(train_loader)
        metrics, _ = evaluate(model.predict_ids, valid, unk)
        history.append({"epoch": epoch, "loss": avg_loss, **metrics})
        print(f"[epoch {epoch}] loss {avg_loss:.4f}  valid {metrics}")

        if metrics["step_acc"] > best_acc:
            best_acc = metrics["step_acc"]
            torch.save({"state_dict": model.state_dict(),
                        "chunk_size": model.chunk_size,
                        "epoch": epoch,
                        "lr": model.lr},
                       out_dir / f"transformer_k{model.chunk_size}.pt")

    save_result(out_dir / f"transformer_k{model.chunk_size}_valid.json", {"lr":model.lr, "history": history, "step_losses": losses})

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["hmm", "transformer"])
    parser.add_argument("--epochs", type=int, default=None, help="epochs 기본값: 100")
    parser.add_argument("--chunk_size", type=int, default=None, help="chunk size(B: 1, C: k). 기본값: base.yaml 값")
    parser.add_argument("--lr", type=float, default=None, help="learning rate. Default: 0.0001")
    args = parser.parse_args()

    model = args.model
    chunk_size = args.chunk_size
    epoch = args.epochs
    lr = args.lr
    if model == "hmm":
        train_hmm()
    elif model == "transformer":
        train_transformer(chunk_size, epoch, lr)

if __name__ == "__main__":
    main()
