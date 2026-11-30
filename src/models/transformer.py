import torch
import torch.nn as nn
from utils import load_config



class transformer(torch.nn.Module):
    def __init__(self, chunk_size=None):
        super().__init__()
        cfg = load_config()["transformer"]
        self.n_words = cfg["n_words"]
        self.n_acrions = cfg["n_actions"]
        self.ffn_dim = cfg["ffn_dim"]
        self.dropout = cfg["dropout"]
        self.num_layers = cfg["num_layers"]
        self.max_src_len = cfg["max_src_len"]
        self.max_tgt_len = cfg["max_tgt_len"]
        self.chunk_size = chunk_size if chunk_size is not None else cfg["chunk_size"]
        self.atten_dim = cfg["atten_dim"]
        self.num_head = cfg["num_head"]


    def EncoderBlock(self):
        """
        Multi-Head-Attention(self-attention) -> add(residual) -> LayerNorm -> FFN -> add(residual) -> 
        LayerNorm
        """

    def DecoderBlock(self):
        """
        Masked-Multihead-Attention(self-attetion) -> add(residual) -> LayerNorm -> Cross-Attention 
        -> add(residual) -> LayerNorm -> FFN -> add(residual) -> LayerNorm 
        """