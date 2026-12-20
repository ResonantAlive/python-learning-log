import torch
import torch.nn as nn
import torch.nn.functional as F  # 使用交叉熵等函数式接口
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
        assert cfg.d_model % cfg.n_head == 0  # 模型维度必须能均分给各个头
        self.n_head = cfg.n_head  # 注意力头数
        self.d_model = cfg.d_model  # 输入和输出的通道维度
        self.d_k = cfg.d_model // cfg.n_head  # 单头维度
        # W^Q、W^K、W^V 合并成一个线性层
        self.qkv_projection = nn.Linear(cfg.d_model, 3 * cfg.d_model)  # 一次线性变换生成拼接的 Q、K、V
        # W^O
        self.out_projection = nn.Linear(cfg.d_model, cfg.d_model)  # 将合并后的各头映射回模型维度
        # 注册下三角因果掩码为缓冲区；对角线及之前可见，未来位置不可见
        self.register_buffer('mask', torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len)).view(1, 1, cfg.max_seq_len, cfg.max_seq_len))  # 下三角为可见位置；buffer 随模型移动但不参与优化
        self.dropout = nn.Dropout(cfg.dropout)  # 注意力权重和输出共用 Dropout 概率

    def forward(self, x):
        B , T , C = x.shape  # B: 批次大小，T: 序列长度，C: 通道数
        hd = C // self.n_head  # 每个注意力头的维度
        q, k, v = self.qkv_projection(x).split(self.d_model, dim=2)  # 3 个 (B, T, C)；在通道维按 d_model 拆出 Q、K、V
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)  # (B, nh, T, hd)；拆头后将头轴移到序列轴前
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)  # K 调整为 (B, n_head, T, hd)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)  # V 调整为 (B, n_head, T, hd)
        att = (q @ k.transpose(-2, -1)) / (hd ** 0.5)  # Q 与 K 点积并除以 sqrt(hd)，得到 (B, n_head, T, T)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))  # 截取当前长度的掩码；未来位置置为 -inf
        att = F.softmax(att, dim=-1)  # 沿键的序列维归一化；被遮挡位置的概率为 0
        att = self.dropout(att)  # 训练时随机丢弃部分注意力权重
        y = att @ v  # 用注意力权重对 V 加权求和
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # 合并多头，恢复 (B, T, C)
        y = self.dropout(self.out_projection(y))  # 输出投影后应用 Dropout
        return y  # 返回注意力结果


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)  # 注意力前的层归一化
        self.attention = CausalSelfAttention(cfg)  # 因果自注意力子层
        self.ln2 = nn.LayerNorm(cfg.d_model)  # 前馈网络前的层归一化
        self.mlp = MLP(cfg)  # 前馈网络子层

    def forward(self, x):
        x = x + self.attention(self.ln1(x))  # Pre-LN 后做注意力并加残差
        x = x + self.mlp(self.ln2(x))  # Pre-LN 后做前馈变换并加残差
        return x  # 返回块的输出


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg  # 保存配置
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)  # 将 token ID 映射到向量
        self.position_embedding = nn.Embedding(cfg.max_seq_len, cfg.d_model)  # 可学习的位置向量
        self.dropout = nn.Dropout(cfg.dropout)  # 嵌入相加后的 Dropout
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])  # 堆叠 n_layer 个 Transformer 块
        self.ln_f = nn.LayerNorm(cfg.d_model)  # 最后一层归一化
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)  # 将隐藏状态映射为各 token 的 logits

    def forward(self, idx, targets=None):
        _, T = idx.shape  # idx 形状为 (B, T)，取序列长度
        assert T <= self.cfg.max_seq_len  # 序列不能超过配置的最大长度
        pos = torch.arange(T, device=idx.device)  # 在输入设备上生成位置索引 0 到 T-1
        x = self.token_embedding(idx) + self.position_embedding(pos)  # token 嵌入与位置嵌入相加
        x = self.dropout(x)  # 对输入嵌入应用 Dropout
        for block in self.blocks:  # 依次通过各个 Transformer 块
            x = block(x)  # 更新隐藏状态
        x = self.ln_f(x)  # 对最终隐藏状态归一化
        logits = self.lm_head(x)  # 得到 (B, T, vocab_size) 的预测分数
        loss = None  # 未提供目标时不计算损失
        if targets is not None:  # 提供目标时计算交叉熵
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))  # 展平批次和序列维度以逐 token 计算损失
        return logits, loss  # 返回预测分数和可选损失
