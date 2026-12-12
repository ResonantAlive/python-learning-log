import torch
import torch.nn as nn
import torch.nn.functional as F
import config as cfg

#this is config, which include the hyperparameter, that can be changed
"""
class GPTConfig:
    vocab_size: int = 6400
    max_seq_len: int = 2048
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 768
    dropout: float = 0.1
"""

class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.linear1 = nn.Linear(cfg.d_model, cfg.d_model * 4)
        self.act = nn.GELU()
        self.linear2 = nn.Linear(cfg.d_model * 4, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x = self.act(self.linear1(x))
        x = self.linear2(x)
        x = self.dropout(x)
        return x

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.d_model = cfg.d_model
        self.d_k = cfg.d_model // cfg.n_head
        # W^Q、W^K、W^V 合并成一个线性层
        self.qkv_projection = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        # W^O
        self.out_projection = nn.Linear(cfg.d_model, cfg.d_model)
        self.register_buffer('mask', torch.ones(cfg.d_model))
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B , T , C = x.shape
        hd = C // self.n_head
        q, k, v = self.(x).split(____, dim=2)  # 3 个 (B, T, C)
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)  # (B, nh, T, hd)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)
