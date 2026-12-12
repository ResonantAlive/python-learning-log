from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int = 6400
    max_seq_len: int = 2048
    batch_size: int = 32
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 768
    dropout: float = 0.1