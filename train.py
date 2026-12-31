import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import config
import model

def get_batch(data, batch, seq_len=4):
    if batch < 1 or seq_len < 1 or len(data) <= seq_len:
        raise ValueError("batch and seq_len must be positive; data needs at least seq_len + 1 items")
    data = torch.as_tensor(data, dtype=torch.long)
    for offset in range(0, len(data) - seq_len, batch):
        starts = range(offset, min(offset + batch, len(data) - seq_len))
        x = torch.stack([data[i:i + seq_len] for i in starts])
        y = torch.stack([data[i + 1:i + seq_len + 1] for i in starts])
        yield x, y

if __name__ == "__main__":
    data_loader = get_batch([10, 11, 12, 13, 14, 15],2,seq_len=4)
    x, y = next(data_loader)
    gpt = model.GPT(config.GPTConfig())
    optimizer = optim.Adam(gpt.parameters(), lr = 1e-3)
    for i in range(100):
        optimizer.zero_grad()
        logits, loss = gpt.forward(x, y)
        print("loss is:", loss)
        loss.backward()
        optimizer.step()