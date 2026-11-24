"""Decoder-only transformer over patient timelines (nanoGPT-style, pre-LayerNorm).

Input embedding = token + learned position + age in whole years. The language-model head is tied to
the token embedding and predicts the next token; the classifier reads the hidden state at the last
real position (the [ANCHOR] token) and outputs one logit per target condition. Batches are right-
padded, so under the causal mask no real position ever attends to padding.
"""

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    n_ages: int
    n_labels: int
    max_len: int = 1024
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128
    dropout: float = 0.2


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head, self.dropout = cfg.n_head, cfg.dropout
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(nn.Linear(cfg.d_model, 4 * cfg.d_model), nn.GELU(),
                                 nn.Linear(4 * cfg.d_model, cfg.d_model), nn.Dropout(cfg.dropout))
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.resid_drop(self.proj(a.transpose(1, 2).reshape(B, T, C)))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        self.age = nn.Embedding(cfg.n_ages, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.cls_head = nn.Linear(cfg.d_model, cfg.n_labels)
        self.apply(self._init)
        for name, p in self.named_parameters():  # GPT-2 scaling of residual projections
            if name.endswith(("proj.weight", "mlp.2.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m: nn.Module):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def hidden(self, tokens: torch.Tensor, ages: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.drop(self.tok(tokens) + self.pos(pos) + self.age(ages))
        for block in self.blocks:
            x = block(x)
        return self.ln_f(x)

    def lm_logits(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.tok.weight.T

    def classify(self, h: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.cls_head(h[torch.arange(h.shape[0], device=h.device), lengths - 1])

    def grow_vocab(self, vocab_size: int):
        """Append token embeddings for tokens added after pretraining; existing ids keep their vectors."""
        old = self.tok.weight.data
        self.tok = nn.Embedding(vocab_size, old.shape[1]).to(old.device)
        nn.init.normal_(self.tok.weight, std=0.02)
        self.tok.weight.data[:len(old)] = old
        self.cfg.vocab_size = vocab_size

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def checkpoint(self) -> dict:
        return {"config": asdict(self.cfg), "state_dict": self.state_dict()}

    @classmethod
    def from_checkpoint(cls, ckpt: dict) -> "GPT":
        model = cls(GPTConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["state_dict"])
        return model


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
