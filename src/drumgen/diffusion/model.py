"""Bidirectional pre-norm Transformer for masked drum-grid generation.

Sequence = [tempo token, one token per tag field] + 192 step tokens. A step token is the sum of
  - the drum state of the 22 articulations: MASK / OFF / ON, with articulation-specific embeddings (a shared table
    would make kit patterns indistinguishable); an ON position that is visible also adds its velocity-layer and
    micro-timing embeddings; masked positions show only MASK;
  - the accompaniment features (linear), a learned step embedding, a bar-position and a beat-in-bar embedding.
Per-step heads read the step tokens: hit [22], velocity [22, 4], offset [22, 8].
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from drumgen.diffusion.data import ACC_DIM, BAR, N_BARS, N_OFF, N_VEL, TAG_FIELDS, TAG_VALUES, A, T

MASK, OFF, ON = 0, 1, 2  # drum state per (step, articulation)


@dataclass
class ModelConfig:
    n_layers: int = 8
    d_model: int = 384
    n_heads: int = 6
    ffn_mult: int = 4
    dropout: float = 0.1
    film: bool = (
        False  # tag conditioning also via zero-initialised FiLM (scale / shift of both LayerNorms) in every block
    )
    self_cond: bool = (
        False  # v2: extra per-cell input = the model's own previous hit prediction (zero-initialised projection)
    )
    remask: bool = False  # v2: PRISM-style correctness head (one extra block + linear on the final hidden states)


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        d = c.d_model
        self.h, self.p = c.n_heads, c.dropout
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, c.ffn_mult * d), nn.GELU(), nn.Linear(c.ffn_mult * d, d))
        self.drop = nn.Dropout(c.dropout)
        # FiLM: [scale1, shift1, scale2, shift2] from the tag conditioning vector; zero-init -> identity at step 0
        self.film = nn.Linear(d, 4 * d) if c.film else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight), nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        B, L, d = x.shape
        h1, h2 = self.ln1(x), None
        if self.film is not None:
            s1, b1, s2, b2 = self.film(cond).unsqueeze(1).chunk(4, -1)
            h1, h2 = h1 * (1 + s1) + b1, (s2, b2)
        q, k, v = self.qkv(h1).view(B, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, L, d)))
        h = self.ln2(x)
        if h2 is not None:
            h = h * (1 + h2[0]) + h2[1]
        return x + self.drop(self.mlp(h))


class MaskedDrumModel(nn.Module):
    n_prefix = 1 + len(TAG_FIELDS)

    def __init__(self, c: ModelConfig = ModelConfig()):
        super().__init__()
        d = c.d_model
        # one-hot [state 3 | velocity layer 4 | offset 8] per articulation -> sum of articulation-specific embeddings
        self.drum_in = nn.Linear(A * (3 + N_VEL + N_OFF), d, bias=False)
        self.acc_in = nn.Linear(ACC_DIM, d)
        self.step_emb, self.bar_emb, self.beat_emb = nn.Embedding(T, d), nn.Embedding(BAR, d), nn.Embedding(4, d)
        self.tag_emb = nn.ModuleList(nn.Embedding(1 + len(TAG_VALUES[f]), d) for f in TAG_FIELDS)  # index 0 = NULL
        self.tempo = nn.Sequential(nn.Linear(N_BARS, d), nn.GELU(), nn.Linear(d, d))
        # conditioning vector of the FiLM path: concatenated tag embeddings -> d (None when film is off)
        self.cond_mlp = nn.Sequential(nn.Linear(len(TAG_FIELDS) * d, d), nn.SiLU()) if c.film else None
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.ln_f = nn.LayerNorm(d)
        # self-conditioning input: [logit(p_prev) / 8, p_prev] per articulation (both 0 = "no previous prediction")
        self.sc_in = nn.Linear(2 * A, d, bias=False) if c.self_cond else None
        # remask head: P(the committed value of this cell equals gold) per cell, from the final hidden states
        self.rm_block = (
            Block(ModelConfig(d_model=d, n_heads=c.n_heads, ffn_mult=2, dropout=c.dropout)) if c.remask else None
        )
        self.rm_head = nn.Linear(d, A) if c.remask else None
        self.head_hit, self.head_vel, self.head_off = nn.Linear(d, A), nn.Linear(d, A * N_VEL), nn.Linear(d, A * N_OFF)
        self.apply(self._init)
        for blk in self.blocks:  # _init above overwrote the zero init of the FiLM layers
            if blk.film is not None:
                nn.init.zeros_(blk.film.weight), nn.init.zeros_(blk.film.bias)
        if self.sc_in is not None:  # zero init -> step-0 function equals the checkpoint it starts from
            nn.init.zeros_(self.sc_in.weight)
        pos = torch.arange(T)
        self.register_buffer("pos", pos, persistent=False)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, state, vel, off, acc, tags, beat_s, prev_p=None, want_remask: bool = False):
        """state [B,T,A] in {MASK,OFF,ON}; vel/off [B,T,A] int (read only where state == ON); acc [B,T,56] float;
        tags [B,8] int (0 = NULL); beat_s [B,4] seconds; prev_p [B,T,A] (self_cond models): previous hit probabilities,
        only read at MASK cells (None = no previous prediction). -> hit [B,T,A], vel [B,T,A,4], off [B,T,A,8] logits;
        with want_remask additionally g [B,T,A] logits of "this cell's committed value is correct"."""
        B = state.shape[0]
        on = (state == ON).unsqueeze(-1)
        onehot = torch.cat([F.one_hot(state, 3), F.one_hot(vel, N_VEL) * on, F.one_hot(off, N_OFF) * on], -1)
        x = self.drum_in(onehot.flatten(2).to(self.acc_in.weight.dtype)) + self.acc_in(acc)
        x = x + (self.step_emb(self.pos) + self.bar_emb(self.pos % BAR) + self.beat_emb((self.pos % BAR) // 12))
        tempo = self.tempo((torch.log(beat_s) - math.log(0.5)).to(x.dtype)).unsqueeze(1)
        fields = [e(tags[:, j]) for j, e in enumerate(self.tag_emb)]
        cond = self.cond_mlp(torch.cat(fields, -1)) if self.cond_mlp is not None else None
        if self.sc_in is not None and prev_p is not None:
            pp = prev_p.float().clamp(1e-4, 1 - 1e-4) * (state == MASK)
            f = torch.cat([torch.logit(pp.clamp(min=1e-4)).clamp(-8, 8) / 8 * (pp > 0), pp], -1)
            x = x + self.sc_in(f.to(x.dtype))
        x = self.drop(torch.cat([tempo, torch.stack(fields, 1), x], 1))
        for blk in self.blocks:
            x = blk(x, cond)
        x = self.ln_f(x[:, self.n_prefix :])
        out = self.head_hit(x), self.head_vel(x).view(B, T, A, N_VEL), self.head_off(x).view(B, T, A, N_OFF)
        if want_remask:
            assert self.rm_head is not None, "model was built without the remask head"
            return out + (self.rm_head(self.rm_block(x)),)
        return out


def load_checkpoint(path: str, device) -> tuple[MaskedDrumModel, dict]:
    """best.pt / last.pt written by scripts/diffusion/train.py -> (eval-mode model, its config)."""
    ck = torch.load(path, map_location=device, weights_only=True)
    model = MaskedDrumModel(ModelConfig(**ck["cfg"]["model"])).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck["cfg"]


def init_from_checkpoint(model: MaskedDrumModel, path: str, device) -> list[str]:
    """Load the weights of a (possibly FiLM-less) checkpoint into ``model``; returns the keys that were not in it.
    Only FiLM parameters may be missing (they are identity-initialised, so the step-0 function equals the
    checkpoint's)."""
    ck = torch.load(path, map_location=device, weights_only=True)
    res = model.load_state_dict(ck["model"], strict=False)
    assert not res.unexpected_keys, res.unexpected_keys
    assert all(".film." in k or k.startswith(("cond_mlp.", "sc_in.", "rm_")) for k in res.missing_keys), (
        res.missing_keys
    )
    return list(res.missing_keys)
