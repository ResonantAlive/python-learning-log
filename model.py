import torch
import torch.nn as nn
import torch.nn.functional as F  # 使用交叉熵等函数式接口
import config as cfg
from config import GPTConfig


"""
attention!
if you want to use config, when you are instantiating anything which needs config, you have to use 

r = CausalSelfAttention(config)

"""



config = GPTConfig()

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
        assert cfg.d_model % cfg.n_head == 0  # 模型维度必须能均分给各个头
        self.n_head = cfg.n_head  # 注意力头数
        self.d_model = cfg.d_model  # 输入和输出的通道维度
        self.d_k = cfg.d_model // cfg.n_head  # 单头维度
        # W^Q、W^K、W^V 合并成一个线性层
        self.qkv_projection = nn.Linear(cfg.d_model, 3 * cfg.d_model)  # 一次线性变换生成拼接的 Q、K、V
        # W^O
        self.out_projection = nn.Linear(cfg.d_model, cfg.d_model)  # 将合并后的各头映射回模型维度
        # 注册下三角因果掩码为缓冲区；对角线及之前可见，未来位置不可见
        """
        #原版，未优化占用
        self.register_buffer(
            'mask',
            torch.tril(     #torch.tril can return the lower triangular part of the matrix (2-D tensor) or batch of matrices input, the other elements of the result tensor out are set to 0.
                torch.ones(cfg.max_seq_len, cfg.max_seq_len) # torch.ones can creat a matrix which full of one.
            ).view(1, 1, cfg.max_seq_len, cfg.max_seq_len)
        )
        self.dropout = nn.Dropout(cfg.dropout)  # 注意力权重和输出共用 Dropout 概率        
        """

        self.dropout = nn.Dropout(cfg.dropout)


    def forward(self, x):
        B, T, C = x.shape
        print("BTC's shape:",x.shape)
        q, k, v = self.qkv_projection(x).split(self.d_model, dim=-1)
        q = q.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        y = F.scaled_dot_product_attention( #使用PyTorch 内置的高效注意力，后期可以兼容flashattention
            q,
            k,
            v,
            is_causal=True,
            dropout_p=self.dropout.p if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.dropout(self.out_projection(y))
        return y


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)  # 注意力前的层归一化
        self.attention = CausalSelfAttention(cfg)  # 因果自注意力子层
        self.ln2 = nn.LayerNorm(cfg.d_model)  # 前馈网络前的层归一化
        self.mlp = MLP(cfg)  # 前馈网络子层

    def forward(self, x):
        """
        这里的 ”x + n“即为Residual Connection(残差连接)，残差连接使神经网络不必完全重新生成输入，而是可以学习如何在原始输入的基础上进行调整。
        它的主要作用是：
            - 保留原始信息。
            - 改善梯度传播。
            - 让深层神经网络更容易训练。
        """
        normalized_x = self.ln1(x)  # 归一化
        attention_output = self.attention(normalized_x)
        x = x + attention_output
        normalized_x = self.ln2(x) #第二次归一化
        mlp_output = self.mlp(normalized_x)
        x = x + mlp_output
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg  # 保存配置
        self.layers = cfg.n_layer
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)  # 将 token ID 映射到向量
        self.position_embedding = nn.Embedding(cfg.max_seq_len, cfg.d_model)  # 可学习的位置向量
        self.dropout = nn.Dropout(cfg.dropout)  # 嵌入相加后的 Dropout
        blocks = [] #原为列表推导式，比较难懂，更改为如下展开式。
        for i in range(self.layers):
            block = TransformerBlock(cfg) #实例化单个block
            blocks.append(block) #堆叠block,把当前块加入列表
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(cfg.d_model)  # 最后一层归一化
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)  # 将隐藏状态映射为各 token 的 logits

    def forward(self, idx, targets=None):
        B, T = idx.shape  # idx 形状为 (B, T)，取序列长度
        assert T <= self.cfg.max_seq_len , "Now length of sequence is more than max_seq_len "  # 序列不能超过配置的最大长度
        position_encoding = torch.arange(T, device=idx.device)  # 在输入设备上生成位置索引 0 到 T-1
        x = self.token_embedding(idx) + self.position_embedding(position_encoding)  # token 嵌入与位置嵌入相加，tokenizer后输出的tokenid变为该token向量，该向量加上position向量得出变换后的x（即为输入）
        x = self.dropout(x)  # 对输入嵌入应用 Dropout
        for block in self.blocks:  # 依次通过各个 Transformer 块
            x = block(x)  # 更新隐藏状态
        x = self.ln_f(x)  # 对最终隐藏状态归一化
        logits = self.lm_head(x)  # 得到 (B, T, vocab_size) 的预测分数
        loss = None  # 未提供目标时不计算损失
        if targets is not None:  # 提供目标时计算交叉熵
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))  # 展平批次和序列维度以逐 token 计算损失
        return logits, loss  # 返回预测分数和可选损失

