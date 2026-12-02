import torch
import torch.nn as nn
from src.utils import load_config
from src.vocab.make_vocab import load_vocab, load_data, to_ids, encode, decode, tokenize

class EncoderBlock(nn.Module):
    """
    Multi-Head-Attention(self-attention) -> add(residual) -> LayerNorm -> FFN -> add(residual) -> 
    LayerNorm
    """
    def __init__(self, atten_dim, ffn_dim, num_head, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.self_atten = nn.MultiheadAttention(
            atten_dim,
            num_heads=num_head,
            dropout=dropout,
            batch_first=True
            )
        self.Norm1 = nn.LayerNorm(atten_dim)
        self.ffn = nn.Sequential(
            nn.Linear(atten_dim, ffn_dim),
            nn.ReLU(),
            nn.Linear(ffn_dim, atten_dim)
        )
        self.Norm2 = nn.LayerNorm(atten_dim)

    def forward(self, x, src_pad):
        residual1 = x
        x, score1 = self.self_atten(x, x, x, key_padding_mask=src_pad, need_weights=False)
        x = self.Norm1(residual1 + self.dropout(x))
        residual2 = x
        x = self.ffn(x)
        x = self.Norm2(residual2 + self.dropout(x))
        return x, score1

class DecoderBlock(nn.Module):
    """
    Masked-Multihead-Attention(self-attetion) -> add(residual) -> LayerNorm -> Cross-Attention 
    -> add(residual) -> LayerNorm -> FFN -> add(residual) -> LayerNorm 
    """
    def __init__(self, atten_dim, ffn_dim, num_head, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.self_atten = nn.MultiheadAttention(
            atten_dim,
            num_heads=num_head,
            dropout=dropout,
            batch_first=True
        )
        self.Norm1 = nn.LayerNorm(atten_dim)
        self.cross_atten = nn.MultiheadAttention(
            atten_dim,
            num_heads=num_head,
            dropout=dropout,
            batch_first=True
        )
        self.Norm2 = nn.LayerNorm(atten_dim)
        self.ffn = nn.Sequential(
            nn.Linear(atten_dim, ffn_dim),
            nn.ReLU(),
            nn.Linear(ffn_dim, atten_dim)
        )
        self.Norm3 = nn.LayerNorm(atten_dim)

    def forward(self, x, enc_out, tgt_pad, enc_pad):
        L = x.size(1)
        tgt_mask = torch.triu(torch.ones((L, L), device=x.device), diagonal=1).bool()
        residual1 = x
        x, score1 = self.self_atten(x, x, x, 
                                    attn_mask=tgt_mask, 
                                    key_padding_mask=tgt_pad , 
                                    need_weights=False)
        x = self.Norm1(residual1 + self.dropout(x))
        residual2 = x
        x, score2 = self.cross_atten(x, enc_out, enc_out, 
                                     key_padding_mask=enc_pad, 
                                     need_weights=False)
        x = self.Norm2(residual2 + self.dropout(x))
        residual3 = x
        x = self.ffn(x)
        x = self.Norm3(residual3 + self.dropout(x))
        return x, score1, score2


class transformer(torch.nn.Module):
    def __init__(self, chunk_size=None, epochs=None, lr=None):
        super().__init__()
        cfg = load_config()["transformer"]
        self.chunk_size = chunk_size if chunk_size is not None else cfg["chunk_size"]
        self.epochs = epochs if epochs is not None else cfg["epochs"]
        self.lr = lr if lr is not None else cfg["lr"]
        self.n_words = cfg["n_words"]
        self.n_actions = cfg["n_actions"]
        self.ffn_dim = cfg["ffn_dim"]
        self.dropout = cfg["dropout"]
        self.num_layers = cfg["num_layers"]
        self.max_src_len = cfg["max_src_len"]
        self.max_tgt_len = cfg["max_tgt_len"]
        self.atten_dim = cfg["atten_dim"]
        self.num_head = cfg["num_head"]
        self.words_itos, self.words_stoi = load_vocab("words")
        self.actions_itos, self.actions_stoi = load_vocab("actions")
        self.drop = nn.Dropout(self.dropout)
        # Embedding 
        self.word_Embedding = nn.Embedding(self.n_words, self.atten_dim, padding_idx=0)
        self.action_Embedding = nn.Embedding(self.n_actions, self.atten_dim, padding_idx=0)
        # positional Embedding(learnable)
        self.word_Positional_Embedding = nn.Embedding(self.max_src_len, self.atten_dim)
        self.action_Positional_Embedding = nn.Embedding(self.max_tgt_len, self.atten_dim)
        # Last Linear Layer(청크 사이즈만큼 액션 예측)
        self.fc_out = nn.Linear(self.atten_dim, self.chunk_size * self.n_actions)

        self.encoder = nn.ModuleList(
            [EncoderBlock(
                self.atten_dim, 
                self.ffn_dim, 
                self.num_head, 
                self.dropout) 
                for _ in range(self.num_layers)]
                )

        self.decoder = nn.ModuleList(
            [DecoderBlock(
                self.atten_dim, 
                self.ffn_dim, 
                self.num_head, 
                self.dropout) 
                for _ in range(self.num_layers)]
                )

    @torch.no_grad()
    def predict_ids(self, steps):
        self.eval()
        device = next(self.parameters()).device
        sep = self.words_stoi["<sep>"]
        bos = self.actions_stoi["<bos>"]
        n_special = len(load_config()["tokens"]["actions_special"])

        src_ids = []
        for sent in steps:
            src_ids += sent + [sep]
        src = torch.tensor([src_ids[:self.max_src_len]], device=device)

        T = len(steps)
        tgt = torch.tensor([[bos]], device=device)
        out =[]
        while len(out) < T:
            #print(src.shape, tgt.shape)
            #print("len(out):", len(out), "T:", T)
            logits = self.forward(src, tgt)
            last = logits[0,-1].clone()
            last[:, :n_special] = float("-inf")
            nxt  = last.argmax(dim=-1).tolist()[: T - len(out)]
            out += nxt
            tgt = torch.cat([tgt, torch.tensor([nxt], device=device)], dim=1)
        return out

    def predict(self, sentences):
        steps = [encode(tokenize(s), self.words_stoi) for s in sentences]
        ids = self.predict_ids(steps)
        return decode(ids, self.actions_itos)

    def forward(self, src, tgt):
        B, Lt = tgt.shape
        src_pad = (src == 0)
        tgt_pad = (tgt == 0)
        src_pos = torch.arange(src.size(1), device=src.device)
        tgt_pos = torch.arange(tgt.size(1), device=tgt.device)

        src_embedding = self.drop(self.word_Embedding(src) + self.word_Positional_Embedding(src_pos))
        tgt_embedding = self.drop(self.action_Embedding(tgt) + self.action_Positional_Embedding(tgt_pos))

        x = src_embedding
        for layer in self.encoder:
            x, enc_score1 = layer(x, src_pad)
        enc_out = x

        y = tgt_embedding
        for layer in self.decoder:
            y, dec_score1, dec_score2 = layer(y, enc_out, tgt_pad, src_pad)

        logits = self.fc_out(y).view(B, Lt, self.chunk_size, self.n_actions)
        return logits

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path, map_location="cpu")
        model = cls(chunk_size=ckpt["chunk_size"])
        model.load_state_dict(ckpt["state_dict"])
        return model

# 확인용
if __name__ == "__main__":
    model = transformer()
    src = torch.randint(1, 1222, (2, 30))     
    tgt = torch.randint(4, 606, (2, 8))        
    print(model(src, tgt).shape)            
    model_c = transformer(chunk_size=4)
    print(model_c(src, tgt).shape)
    print(model.predict(["walk to the fridge", "pick up the apple"]))   # 학습 전이라 무작위 행동 2개
    print(model_c.predict(["walk to the fridge", "pick up the apple", "go to the sink"]))   # chunk 4인데 3개만 나와야 함

