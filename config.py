from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int = 16 #29/12/2026 changed, for test.
    max_seq_len: int = 8 #29/12/2026 changed, for test.
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 768
    dropout: float = 0.1
    RoPE_base: int = 1e4 #We try to use RoPE position encoding