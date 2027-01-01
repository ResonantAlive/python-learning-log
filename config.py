from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int = 32768 #29/12/2026 changed, for training
    max_seq_len: int = 1024 #29/12/2026 changed, for training.
    n_layer: int = 6
    n_head: int = 6
    d_model: int = 768
    dropout: float = 0.1
    RoPE_base: int = 1e4 #We try to use RoPE position encoding


class TokenizerConfig(GPTConfig):
    #vocab_size has been defined in GPTConfig
    min_frequency: int = 2
    special_tokens: list = [
    # 基础控制
    "<|endoftext|>",
    "<|pad|>",

    # ChatML
    "<|im_start|>",
    "<|im_end|>",

    # Thinking
    "<think>",
    "</think>",

    # 工具调用
    "<|tool_call_start|>",
    "<|tool_call_end|>",
    "<|tool_result_start|>",
    "<|tool_result_end|>",

    # 数学
    "<|math_start|>",
    "<|math_end|>",

    # 代码填充 FIM
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    ]

