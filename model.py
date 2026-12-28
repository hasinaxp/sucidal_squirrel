"""A small decoder-only transformer: RoPE, grouped-query attention, SwiGLU, RMSNorm.

Two additions, both of which do nothing at the start of training:
- U-net skips: what goes into block i also goes into its mirror image, block layers - 1 - i,
  with a learned weight per feature. So the last block sees the token embeddings again.
- Head gates: every position scales the output of each attention head by 0 to 2.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    dim: int = 256
    context: int = 512
    layers: int = 8
    heads: int = 8
    kv_heads: int = 2  # each key/value head is shared by heads / kv_heads query heads
    hidden: int = 704  # SwiGLU width, about 8/3 * dim
    rope_theta: float = 10000.0
    dropout: float = 0.0
    skips: bool = True
    head_gates: bool = True


def rope_table(head_dim, context, theta):
    """cos and sin of every position's rotation angles, each (context, head_dim / 2)."""
    frequencies = 1.0 / theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(context).float(), frequencies)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate consecutive pairs of features of x (batch, heads, length, head_dim)."""
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        assert c.dim % c.heads == 0 and c.heads % c.kv_heads == 0
        self.heads, self.kv_heads, self.head_dim = c.heads, c.kv_heads, c.dim // c.heads
        self.dropout = c.dropout
        self.q = nn.Linear(c.dim, c.heads * self.head_dim, bias=False)
        self.kv = nn.Linear(c.dim, 2 * c.kv_heads * self.head_dim, bias=False)
        self.out = nn.Linear(c.dim, c.dim, bias=False)
        self.head_gate = nn.Linear(c.dim, c.heads) if c.head_gates else None

    def forward(self, x, cos, sin, mask=None, cache=None):
        batch, length, _ = x.shape
        gates = None if self.head_gate is None else 2 * torch.sigmoid(self.head_gate(x))  # (batch, length, heads)
        q = self.q(x).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(x).view(batch, length, 2 * self.kv_heads, self.head_dim).transpose(1, 2).chunk(2, dim=1)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if cache:
                k, v = torch.cat((cache[0], k), dim=2), torch.cat((cache[1], v), dim=2)
            cache[:] = [k, v]  # stored before repeating, which is what GQA saves
        repeats = self.heads // self.kv_heads
        k, v = k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None,
                                           dropout_p=self.dropout if self.training else 0.0)
        x = x.transpose(1, 2)
        if gates is not None:
            x = x * gates[..., None]
        return self.out(x.reshape(batch, length, -1))


class FeedForward(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate = nn.Linear(c.dim, c.hidden, bias=False)
        self.up = nn.Linear(c.dim, c.hidden, bias=False)
        self.out = nn.Linear(c.hidden, c.dim, bias=False)

    def forward(self, x):
        return self.out(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attention_norm, self.attention = nn.RMSNorm(c.dim, eps=1e-5), Attention(c)
        self.feed_forward_norm, self.feed_forward = nn.RMSNorm(c.dim, eps=1e-5), FeedForward(c)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x, cos, sin, mask=None, cache=None):
        x = x + self.dropout(self.attention(self.attention_norm(x), cos, sin, mask, cache))
        return x + self.dropout(self.feed_forward(self.feed_forward_norm(x)))


class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = c = config
        self.embedding = nn.Embedding(c.vocab_size, c.dim)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        # weights of the skip into each block of the second half, starting with the innermost pair
        self.skip_weights = nn.Parameter(torch.zeros(c.layers // 2, c.dim)) if c.skips else None
        self.norm = nn.RMSNorm(c.dim, eps=1e-5)
        self.head = nn.Linear(c.dim, c.vocab_size, bias=False)
        self.head.weight = self.embedding.weight
        cos, sin = rope_table(c.dim // c.heads, c.context, c.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        for name, p in self.named_parameters():
            if "head_gate" in name:
                nn.init.zeros_(p)  # every gate starts at 1
            elif p.dim() == 2 and name != "skip_weights":
                # layers that write into the residual stream start smaller
                scale = (2 * c.layers) ** -0.5 if name.endswith("out.weight") else 1.0
                nn.init.normal_(p, std=0.02 * scale)

    def hidden_states(self, tokens, start=0, mask=None, caches=None):
        end = start + tokens.shape[1]
        if end > self.config.context:
            raise ValueError(f"sequence of {end} tokens exceeds the context of {self.config.context}")
        x, cos, sin = self.embedding(tokens), self.cos[start:end], self.sin[start:end]
        half, waiting = len(self.blocks) // 2, []
        for i, block in enumerate(self.blocks):
            if self.skip_weights is not None:
                if i < half:
                    waiting.append(x)
                elif waiting and i >= len(self.blocks) - half:  # an odd number of blocks has one without a partner
                    x = x + self.skip_weights[half - len(waiting)] * waiting.pop()
            x = block(x, cos, sin, mask, None if caches is None else caches[i])
        return self.norm(x)

    def forward(self, tokens, targets=None):
        """Logits, or with targets the mean loss over positions where target >= 0."""
        x = self.hidden_states(tokens)
        if targets is None:
            return self.head(x)
        keep = targets >= 0  # skip the output layer where there is no loss
        return F.cross_entropy(self.head(x[keep]).float(), targets[keep])

    @torch.inference_mode()
    def generate(self, prompts, end_token, max_new=None):
        """Greedy continuation of each prompt (lists of token ids), without the end token."""
        device = self.cos.device
        longest = max(map(len, prompts))
        room = self.config.context - longest
        if room < 1:
            raise ValueError(f"prompt of {longest} tokens leaves no room in the context of {self.config.context}")
        steps = room if max_new is None else min(max_new, room)
        # Pad on the left so all prompts end together. RoPE only sees relative
        # positions, so the shift changes nothing as long as padding is masked.
        tokens = torch.full((len(prompts), longest), end_token, device=device)
        visible = torch.zeros(len(prompts), longest, dtype=torch.bool, device=device)
        for i, prompt in enumerate(prompts):
            tokens[i, longest - len(prompt):] = torch.tensor(prompt, device=device)
            visible[i, longest - len(prompt):] = True
        causal = torch.ones(longest, longest, dtype=torch.bool, device=device).tril()
        # padding rows may see themselves: a row with nothing visible would give NaN
        mask = (causal & visible[:, None, :]) | torch.eye(longest, dtype=torch.bool, device=device)
        mask = mask[:, None]
        caches = [[] for _ in self.blocks]
        done = torch.zeros(len(prompts), dtype=torch.bool, device=device)
        start, output = 0, []
        for _ in range(steps):
            x = self.hidden_states(tokens, start, mask, caches)
            start += tokens.shape[1]
            tokens = self.head(x[:, -1]).argmax(-1).masked_fill(done, end_token)[:, None]
            output.append(tokens)
            done |= tokens[:, 0] == end_token
            if done.all():
                break
            visible = torch.cat((visible, visible.new_ones(len(prompts), 1)), dim=1)
            mask = visible[:, None, None, :]
        rows = torch.cat(output, dim=1).tolist()
        return [row[:row.index(end_token)] if end_token in row else row for row in rows]
