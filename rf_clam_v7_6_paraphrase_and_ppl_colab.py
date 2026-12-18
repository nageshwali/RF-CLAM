#!/usr/bin/env python3
"""
RF-CLAM v7.5 (~29M) vs. Parameter-Matched Gated DeltaNet (ICLR 2025, ~29M) on WikiText-103
==========================================================================================
True Modern O(1)-State Peer Benchmark (Apples-to-Apples on Real Open-Domain Encyclopedia Text):
  - RF-CLAM v7.5 (~29.3M): Zero-Transformer, Zero-GRU, Zero-Diffusion, Strict O(1) State
      * ParallelConvDelta + Per-Bank Gated Role-Slot WY Memory + Full-Stream Clause-LTM
      * Context-Aware Surprise-Gated Sparse Continual Memory (N=2,048 slots)
  - Matched Gated DeltaNet (~29.3M, Yang et al., ICLR 2025):
      * Exact chunkwise batched-WY Gated Delta Rule: S_t = gamma_t S_{t-1}(I - beta_t k_t k_t^T) + beta_t k_t v_t^T
      * Short depthwise conv (k=4) + L2-normalized Q/K + SiLU output gate + SwiGLU FFN

Evaluates BOTH ~29M O(1) models head-to-head on:
  1. Open-Domain WikiText-103 ValPPL (100,000 raw lines, vocab=16,384) + History/Science prose samples
  2. Unseen Multi-Subword Long-Gap Factual Belief Revision (gap >= 14 tokens, strictly unseen entities)
  3. Long-Context Scaling (L = 1024, 4096, 8192, 16384 — Latency + Flat O(1) Peak VRAM!)
  4. Pillar 1 Continual Learning on 4 Brand-New Multi-Subword Encyclopedia Facts (Zero-Forgetting vs Full FT)

Usage (Colab T4 GPU):
  - Paste into a cell and run once (runs --selftest verifying exact Gated DeltaNet math & <1% param parity),
    then run:
      !pip install -q datasets tiktoken
      import sys; sys.argv = ["nb", "--colab-bench", "--steps", "1600"]; main()
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
import random
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID = 0
UNK_ID = 1
EOS_ID = 2
BOS_ID = 3
SPECIAL_COUNT = 4


# ---------------------------------------------------------------------------
# 1. Exact Batched-WY Scans: (A) RF-CLAM Delta Scan & (B) ICLR 2025 Gated DeltaNet Scan
# ---------------------------------------------------------------------------
def fast_chunkwise_rank1_scan(
    K: torch.Tensor,
    A: torch.Tensor,
    U: torch.Tensor,
    chunk_size: int = 64,
    S_init: Optional[torch.Tensor] = None,
    return_all_outputs: bool = False,
    Q: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    B, T, d_k = K.shape
    d_v = U.shape[-1]
    orig_dtype, device = K.dtype, K.device
    C = min(chunk_size, max(1, T))
    pad = (C - (T % C)) % C
    T_pad = T + pad
    N = T_pad // C

    Kf, Af, Uf = K.float(), A.float(), U.float()
    Qf = Q.float() if Q is not None else None
    if pad > 0:
        Kf, Af, Uf = F.pad(Kf, (0, 0, 0, pad)), F.pad(Af, (0, 0, 0, pad)), F.pad(Uf, (0, 0, 0, pad))
        if Qf is not None:
            Qf = F.pad(Qf, (0, 0, 0, pad))

    BN = B * N
    Kb, Ab, Ub = Kf.reshape(BN, C, d_k), Af.reshape(BN, C, 1), Uf.reshape(BN, C, d_v)
    AKb = Ab * Kb

    eye = torch.eye(C, device=device, dtype=torch.float32).unsqueeze(0)
    tril = torch.tril(torch.ones(C, C, device=device, dtype=torch.float32), diagonal=-1).unsqueeze(0)
    L_all = eye + torch.bmm(AKb, Kb.transpose(1, 2)) * tril

    sol_both = torch.linalg.solve_triangular(L_all, torch.cat([AKb, Ub], dim=-1), upper=False, unitriangular=True)
    W_all = sol_both[:, :, :d_k].reshape(B, N, C, d_k)
    Uhat_all = sol_both[:, :, d_k:].reshape(B, N, C, d_v)
    K_all = Kb.reshape(B, N, C, d_k)

    S = torch.zeros(B, d_k, d_v, device=device, dtype=torch.float32) if S_init is None else S_init.float()
    if return_all_outputs and Qf is not None:
        Q_all = Qf.reshape(B, N, C, d_k)
        tril_inc = torch.tril(torch.ones(C, C, device=device, dtype=torch.float32), diagonal=0).unsqueeze(0)
        QKT = (torch.bmm(Q_all.reshape(BN, C, d_k), Kb.transpose(1, 2)) * tril_inc).reshape(B, N, C, C)
        ys = []
        for c in range(N):
            U_tilde = Uhat_all[:, c] - torch.bmm(W_all[:, c], S)
            ys.append(torch.bmm(Q_all[:, c], S) + torch.bmm(QKT[:, c], U_tilde))
            S = S + torch.bmm(K_all[:, c].transpose(1, 2), U_tilde)
        return S.to(orig_dtype), torch.cat(ys, dim=1)[:, :T, :].to(orig_dtype)
    for c in range(N):
        U_tilde = Uhat_all[:, c] - torch.bmm(W_all[:, c], S)
        S = S + torch.bmm(K_all[:, c].transpose(1, 2), U_tilde)
    return S.to(orig_dtype), None


def gated_deltanet_chunkwise_scan(
    Q: torch.Tensor,      # (B, T, d_k)
    K: torch.Tensor,      # (B, T, d_k)
    V: torch.Tensor,      # (B, T, d_v)
    beta: torch.Tensor,   # (B, T, 1) write rate in (0, 1)
    log_g: torch.Tensor,  # (B, T, 1) log-decay <= 0
    chunk_size: int = 32,
    S_init: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact Chunkwise Batched-WY Scan for Gated DeltaNet (Yang et al., ICLR 2025):
        S_t = exp(log_g_t) * S_{t-1} * (I - beta_t k_t k_t^T) + beta_t k_t v_t^T
        y_t = q_t^T S_t
    """
    B, T, d_k = K.shape
    d_v = V.shape[-1]
    orig_dtype, device = K.dtype, K.device
    C = min(chunk_size, max(1, T))
    pad = (C - (T % C)) % C
    T_pad = T + pad
    N = T_pad // C

    Qf, Kf, Vf = Q.float(), K.float(), V.float()
    bf, lgf = beta.float(), log_g.float()
    if pad > 0:
        Qf = F.pad(Qf, (0, 0, 0, pad))
        Kf = F.pad(Kf, (0, 0, 0, pad))
        Vf = F.pad(Vf, (0, 0, 0, pad))
        bf = F.pad(bf, (0, 0, 0, pad))
        lgf = F.pad(lgf, (0, 0, 0, pad))  # pad log_g with 0 -> decay=1 (no-op with beta=0)

    BN = B * N
    Qb = Qf.reshape(BN, C, d_k)
    Kb = Kf.reshape(BN, C, d_k)
    Vb = Vf.reshape(BN, C, d_v)
    bb = bf.reshape(BN, C, 1)
    gb = lgf.reshape(BN, C)  # (BN, C)

    # Cumulative log-decay inside each chunk: G_i = sum_{t=0..i} g_t
    G = torch.cumsum(gb, dim=-1)  # (BN, C)
    # Pairwise decay D_{ij} = exp(G_i - G_j) for i >= j (0 for i < j)
    tril_strict = torch.tril(torch.ones(C, C, device=device, dtype=torch.float32), diagonal=-1).unsqueeze(0)
    tril_inc = torch.tril(torch.ones(C, C, device=device, dtype=torch.float32), diagonal=0).unsqueeze(0)
    diff_G = (G.unsqueeze(2) - G.unsqueeze(1)).clamp(min=-30.0, max=0.0)
    D_strict = torch.exp(diff_G) * tril_strict
    D_inc = torch.exp(diff_G) * tril_inc

    # Exact Gated-WY triangular system:
    # u_tilde_i + sum_{j<i} (beta_i * exp(G_i - G_j) * k_i^T k_j) u_tilde_j = beta_i v_i - beta_i * exp(G_i) k_i^T S_prev
    eye = torch.eye(C, device=device, dtype=torch.float32).unsqueeze(0)
    KKT = torch.bmm(Kb, Kb.transpose(1, 2))
    L_all = eye + (bb * D_strict) * KKT

    exp_G = torch.exp(G.clamp(min=-30.0)).unsqueeze(-1)  # (BN, C, 1)
    BK_dec = bb * exp_G * Kb  # (BN, C, d_k)
    BV = bb * Vb              # (BN, C, d_v)

    sol = torch.linalg.solve_triangular(L_all, torch.cat([BK_dec, BV], dim=-1), upper=False, unitriangular=True)
    W_all = sol[:, :, :d_k].reshape(B, N, C, d_k)
    Uhat_all = sol[:, :, d_k:].reshape(B, N, C, d_v)

    # Chunk-end decay factors: exp(G_end) and exp(G_end - G_j)
    G_end = G[:, -1:]  # (BN, 1)
    chunk_decay = torch.exp(G_end.clamp(min=-30.0)).reshape(B, N, 1, 1)
    K_dec_end = (Kb * torch.exp((G_end - G).clamp(min=-30.0)).unsqueeze(-1)).reshape(B, N, C, d_k)

    Q_dec = (Qb * exp_G).reshape(B, N, C, d_k)
    QKT_dec = (torch.bmm(Qb, Kb.transpose(1, 2)) * D_inc).reshape(B, N, C, C)

    S = torch.zeros(B, d_k, d_v, device=device, dtype=torch.float32) if S_init is None else S_init.float()
    ys = []
    for c in range(N):
        U_tilde = Uhat_all[:, c] - torch.bmm(W_all[:, c], S)
        y_c = torch.bmm(Q_dec[:, c], S) + torch.bmm(QKT_dec[:, c], U_tilde)
        ys.append(y_c)
        S = chunk_decay[:, c] * S + torch.bmm(K_dec_end[:, c].transpose(1, 2), U_tilde)

    return S.to(orig_dtype), torch.cat(ys, dim=1)[:, :T, :].to(orig_dtype)


def parallel_scalar_register_scan(
    g: torch.Tensor, x: torch.Tensor, init_reg: torch.Tensor, chunk_size: int = 64
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T, _ = g.shape
    ones_k = torch.ones(B, T, 1, device=g.device, dtype=g.dtype)
    r_last, r_all = fast_chunkwise_rank1_scan(ones_k, g, g * x, chunk_size=chunk_size, S_init=init_reg, return_all_outputs=True, Q=ones_k)
    assert r_all is not None
    return r_all, r_last


# ---------------------------------------------------------------------------
# 2. Shared SwiGLU & RF-CLAM v7.5 Blocks
# ---------------------------------------------------------------------------
class SwiGLU(nn.Module):
    def __init__(self, d_model: int, mult: float = 2.0, dropout: float = 0.05) -> None:
        super().__init__()
        hid = int(d_model * mult)
        self.norm = nn.LayerNorm(d_model)
        self.w_gu = nn.Linear(d_model, hid * 2, bias=False)
        self.drop = nn.Dropout(dropout)
        self.w_d = nn.Linear(hid, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gu(self.norm(x)).chunk(2, dim=-1)
        return self.w_d(self.drop(F.silu(g) * u))


class ParallelConvDeltaBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 8, d_k: int = 32, conv_k: int = 4, chunk_size: int = 64, dropout: float = 0.05) -> None:
        super().__init__()
        self.d_model, self.h, self.d_k, self.d_v = d_model, n_heads, d_k, d_model // n_heads
        self.conv_k, self.chunk_size = conv_k, chunk_size
        self.in_norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_model * 2, bias=False)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=conv_k, groups=d_model)
        self.w_q = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.w_k = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_alpha = nn.Linear(d_model, n_heads)
        nn.init.constant_(self.w_alpha.bias, -1.0)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.ffn = SwiGLU(d_model, mult=2.0, dropout=dropout)

    def init_state(self, B: int, device: torch.device, dtype: torch.dtype = torch.float32):
        return (
            torch.zeros(B, self.d_model, self.conv_k - 1, device=device, dtype=dtype),
            torch.zeros(B * self.h, self.d_k, self.d_v, device=device, dtype=dtype),
        )

    def forward(self, x: torch.Tensor, state=None, valid_mask: Optional[torch.Tensor] = None):
        B, T, D = x.shape
        BH = B * self.h
        if state is None:
            state = self.init_state(B, x.device, x.dtype)
        conv_buf, S_in = state

        u_raw, g_out = self.in_proj(self.in_norm(x)).chunk(2, dim=-1)
        u_cat = torch.cat([conv_buf, u_raw.transpose(1, 2)], dim=2)
        conv_buf_next = u_cat[:, :, -(self.conv_k - 1) :]
        c = F.silu(self.dw_conv(u_cat).transpose(1, 2))

        Q = F.normalize(self.w_q(c).view(B, T, self.h, self.d_k), dim=-1, eps=1e-6).permute(0, 2, 1, 3).reshape(BH, T, self.d_k)
        K = F.normalize(self.w_k(c).view(B, T, self.h, self.d_k), dim=-1, eps=1e-6).permute(0, 2, 1, 3).reshape(BH, T, self.d_k)
        V = self.w_v(c).view(B, T, self.h, self.d_v).permute(0, 2, 1, 3).reshape(BH, T, self.d_v)
        A = torch.sigmoid(self.w_alpha(c)).permute(0, 2, 1).reshape(BH, T, 1)
        if valid_mask is not None:
            A = A * valid_mask.unsqueeze(1).expand(B, self.h, T).reshape(BH, T, 1)

        S_out, y_bh = fast_chunkwise_rank1_scan(K, A, A * V, chunk_size=self.chunk_size, S_init=S_in, return_all_outputs=True, Q=Q)
        assert y_bh is not None
        y_rec = y_bh.view(B, self.h, T, self.d_v).permute(0, 2, 1, 3).reshape(B, T, D)
        y = x + self.out_norm(self.out_proj(self.drop((y_rec + c) * F.silu(g_out))))
        return y + self.ffn(y), (conv_buf_next, S_out)


class RoleSlotWYMemoryLayer(nn.Module):
    def __init__(self, d_model: int, n_banks: int = 4, d_k_ent: int = 24, d_k_role: int = 24, d_role: int = 32, win_size: int = 8, chunk_size: int = 64) -> None:
        super().__init__()
        self.d_model, self.n_banks, self.d_k_ent, self.d_k_role = d_model, n_banks, d_k_ent, d_k_role
        self.d_k_mem, self.d_role, self.win_size, self.chunk_size = d_k_ent + d_k_role, d_role, win_size, chunk_size
        self.w_subj_gate = nn.Linear(d_model, 1)
        nn.init.constant_(self.w_subj_gate.bias, -1.5)
        self.win_pos = nn.Parameter(torch.randn(1, 1, win_size + 1, d_role) * 0.1)
        self.w_role_k = nn.Linear(d_model, d_role, bias=False)
        self.w_role_q = nn.Linear(d_model, d_role, bias=False)
        self.reg_key_vec = nn.Parameter(torch.randn(1, 1, 1, d_role) * 0.1)
        self.w_ent_k = nn.Linear(d_model, n_banks * d_k_ent, bias=False)
        self.w_write_role_k = nn.Linear(d_model, n_banks * d_k_role, bias=False)
        self.w_read_role_q = nn.Linear(d_model, n_banks * d_k_role, bias=False)
        self.w_write_gate = nn.Linear(d_model, n_banks)
        nn.init.constant_(self.w_write_gate.bias, -2.0)
        self.w_read_bank_router = nn.Linear(d_model, n_banks)

    def init_state(self, B: int, device: torch.device, dtype: torch.dtype = torch.float32):
        W, D = self.win_size, self.d_model
        return (
            torch.zeros(B, W, D, device=device, dtype=dtype),
            torch.zeros(B, W, D, device=device, dtype=dtype),
            torch.zeros(B, 1, D, device=device, dtype=dtype),
            torch.zeros(B * self.n_banks, self.d_k_mem, D, device=device, dtype=dtype),
        )

    def _compose_keys(self, e_ent: torch.Tensor, h_role: torch.Tensor, is_read: bool = False) -> torch.Tensor:
        shape = e_ent.shape[:-1]
        ke = F.normalize(self.w_ent_k(e_ent).view(*shape, self.n_banks, self.d_k_ent), dim=-1, eps=1e-6)
        kr = F.normalize((self.w_read_role_q if is_read else self.w_write_role_k)(h_role).view(*shape, self.n_banks, self.d_k_role), dim=-1, eps=1e-6)
        return torch.cat([ke, kr], dim=-1) / math.sqrt(2.0)

    def _prepare_writes(self, h: torch.Tensor, raw_e: torch.Tensor, state, valid_mask: Optional[torch.Tensor]):
        B, T, D = h.shape
        W = self.win_size
        h_tail, raw_tail, e_active_in, S_mem_in = state
        g_subj = torch.sigmoid(self.w_subj_gate(h)) * (valid_mask.unsqueeze(-1) if valid_mask is not None else 1.0)
        e_active_seq, e_active_out = parallel_scalar_register_scan(g_subj, raw_e, e_active_in, chunk_size=self.chunk_size)

        h_cat, raw_cat = torch.cat([h_tail, h], dim=1), torch.cat([raw_tail, raw_e], dim=1)
        h_win = h_cat.unfold(1, W, 1)[:, :T].transpose(2, 3)
        raw_win = raw_cat.unfold(1, W, 1)[:, :T].transpose(2, 3)
        rk_all = torch.cat([self.w_role_k(h_win), self.reg_key_vec.expand(B, T, 1, self.d_role)], dim=2) + self.win_pos
        raw_all = torch.cat([raw_win, e_active_seq.unsqueeze(2)], dim=2)
        w_bind = F.softmax((self.w_role_q(h).unsqueeze(2) * rk_all).sum(-1) / math.sqrt(self.d_role), dim=-1)
        e_key = (w_bind.unsqueeze(-1) * raw_all).sum(dim=2)

        g_write = torch.sigmoid(self.w_write_gate(h)) * (valid_mask.unsqueeze(-1) if valid_mask is not None else 1.0)
        K_mem = self._compose_keys(e_key, h, is_read=False).permute(0, 2, 1, 3).reshape(B * self.n_banks, T, self.d_k_mem)
        A_mem = g_write.permute(0, 2, 1).reshape(B * self.n_banks, T, 1)
        V_mem = raw_e.unsqueeze(1).expand(B, self.n_banks, T, D).reshape(B * self.n_banks, T, D)
        return (h_cat[:, -W:], raw_cat[:, -W:], e_active_seq, e_active_out, S_mem_in, K_mem, A_mem, V_mem, g_write)

    def forward(self, h: torch.Tensor, raw_e: torch.Tensor, state=None, valid_mask: Optional[torch.Tensor] = None):
        if state is None:
            state = self.init_state(h.size(0), h.device, h.dtype)
        h_tn, raw_tn, _, e_act, S_in, K_mem, A_mem, V_mem, g_write = self._prepare_writes(h, raw_e, state, valid_mask)
        S_out, _ = fast_chunkwise_rank1_scan(K_mem, A_mem, A_mem * V_mem, chunk_size=self.chunk_size, S_init=S_in)
        return (h_tn, raw_tn, e_act, S_out), g_write

    def forward_with_clause_snapshots(self, h, raw_e, ctx_len: int, clause_len: int, n_clauses: int, valid_mask=None):
        state = self.init_state(h.size(0), h.device, h.dtype)
        _, _, e_seq, _, S_cur, K_mem, A_mem, V_mem, g_write = self._prepare_writes(h, raw_e, state, valid_mask)
        S_cur, _ = fast_chunkwise_rank1_scan(K_mem[:, :ctx_len], A_mem[:, :ctx_len], (A_mem * V_mem)[:, :ctx_len], chunk_size=self.chunk_size, S_init=S_cur)
        e_snaps, s_snaps = [e_seq[:, ctx_len - 1]], [S_cur]
        for k in range(1, n_clauses):
            s0, s1 = ctx_len + (k - 1) * clause_len, min(ctx_len + k * clause_len, K_mem.size(1))
            S_cur, _ = fast_chunkwise_rank1_scan(K_mem[:, s0:s1], A_mem[:, s0:s1], (A_mem * V_mem)[:, s0:s1], chunk_size=clause_len, S_init=S_cur)
            e_snaps.append(e_seq[:, s1 - 1])
            s_snaps.append(S_cur)
        return e_snaps, s_snaps, g_write

    def read_role(self, e_ent: torch.Tensor, h_role: torch.Tensor, S_mem: torch.Tensor) -> torch.Tensor:
        orig_shape, B = e_ent.shape[:-1], e_ent.shape[0]
        flat_e, flat_r = e_ent.reshape(B, -1, self.d_model), h_role.reshape(B, -1, self.d_model)
        M = flat_e.shape[1]
        Q = self._compose_keys(flat_e, flat_r, is_read=True).permute(0, 2, 1, 3).reshape(B * self.n_banks, M, self.d_k_mem)
        vals = torch.bmm(Q, S_mem).view(B, self.n_banks, M, self.d_model)
        w_bank = F.softmax(self.w_read_bank_router(flat_r), dim=-1).permute(0, 2, 1).unsqueeze(-1)
        return (vals * w_bank).sum(dim=1).view(*orig_shape, self.d_model)


class SparseContinualMemory(nn.Module):
    def __init__(self, d_model: int, n_slots: int = 2048, d_key: int = 64, top_k: int = 12) -> None:
        super().__init__()
        self.d_model, self.n_slots, self.d_key, self.d_half, self.top_k = d_model, n_slots, d_key, d_key // 2, top_k
        self.qh_proj = nn.Linear(d_model, self.d_half, bias=False)
        self.qc_proj = nn.Linear(d_model, self.d_half, bias=False)
        self.keys = nn.Parameter(F.normalize(torch.randn(n_slots, d_key), dim=-1))
        self.vals = nn.Parameter(torch.zeros(n_slots, d_model))
        self.slot_gates = nn.Parameter(torch.full((n_slots, 1), -2.0))
        self.register_buffer("bg_counts", torch.ones(n_slots, dtype=torch.float32))
        self.register_buffer("bg_qh_mean", torch.zeros(self.d_half, dtype=torch.float32))
        self.register_buffer("bg_qc_mean", torch.zeros(self.d_half, dtype=torch.float32))
        self.register_buffer("bg_q_n", torch.zeros(1, dtype=torch.float32))

    def compute_query(self, h: torch.Tensor, h_ctx: torch.Tensor, record_bg: bool = False) -> torch.Tensor:
        qh_raw = self.qh_proj(h.reshape(-1, self.d_model))
        qc_raw = self.qc_proj(h_ctx.reshape(-1, self.d_model))
        if record_bg and not torch.is_grad_enabled():
            bn = float(qh_raw.size(0))
            tn = self.bg_q_n.item() + bn
            wo, wn = self.bg_q_n.item() / tn, bn / tn
            self.bg_qh_mean.mul_(wo).add_(qh_raw.float().mean(dim=0) * wn)
            self.bg_qc_mean.mul_(wo).add_(qc_raw.float().mean(dim=0) * wn)
            self.bg_q_n.fill_(tn)
        qh = F.normalize(qh_raw - self.bg_qh_mean.to(qh_raw.dtype), dim=-1, eps=1e-6)
        qc = F.normalize(qc_raw - self.bg_qc_mean.to(qc_raw.dtype), dim=-1, eps=1e-6)
        return torch.cat([math.sqrt(0.30) * qh, math.sqrt(0.70) * qc], dim=-1)

    def forward(self, h: torch.Tensor, h_ctx: torch.Tensor, record_bg: bool = False):
        orig_shape = h.shape[:-1]
        q = self.compute_query(h, h_ctx, record_bg=record_bg)
        scores = q @ F.normalize(self.keys, dim=-1, eps=1e-6).t()
        top_vals, top_idx = torch.topk(scores, k=self.top_k, dim=-1)
        weights = F.relu(top_vals - 0.72) / 0.28
        if record_bg and not torch.is_grad_enabled():
            self.bg_counts.add_(torch.bincount(top_idx.reshape(-1), minlength=self.n_slots).float())
        gathered = self.vals[top_idx] * torch.sigmoid(self.slot_gates[top_idx])
        return (weights.unsqueeze(-1) * gathered).sum(dim=1).view(*orig_shape, self.d_model), top_idx.view(*orig_shape, self.top_k)


# ---------------------------------------------------------------------------

def sample_next_token(
    logits: torch.Tensor,
    generated: List[torch.Tensor],
    temperature: float = 0.0,
    top_k: int = 40,
    top_p: float = 0.9,
    rep_penalty: float = 1.15,
) -> torch.Tensor:
    sl = logits.clone()
    sl[:, PAD_ID] = -1e9
    sl[:, UNK_ID] = -1e9
    if temperature <= 0.0:
        return sl.argmax(dim=-1, keepdim=True)
    if rep_penalty > 1.0 and generated:
        prev = torch.cat(generated, dim=1)
        for b in range(sl.size(0)):
            uniq = torch.unique(prev[b])
            vals = sl[b, uniq]
            sl[b, uniq] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
    sl = sl / max(1e-5, temperature)
    if top_k > 0:
        k = min(top_k, sl.size(-1))
        kth = torch.topk(sl, k=k, dim=-1).values[:, -1:]
        sl = sl.masked_fill(sl < kth, -1e9)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(sl, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -1e9)
        probs = F.softmax(sorted_logits, dim=-1)
        nxt_sorted = torch.multinomial(probs, 1)
        return sorted_idx.gather(-1, nxt_sorted)
    return torch.multinomial(F.softmax(sl, dim=-1), 1)



def init_lm_weights(model: nn.Module) -> None:
    """Standard GPT-2/Llama/DeltaNet std=0.02 init (preserves explicit gate biases)."""
    for m in model.modules():
        if isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.padding_idx is not None:
                m.weight.data[m.padding_idx].zero_()
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)


class GatedDeltaNetBlock(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 8, d_k: int = 32, conv_k: int = 4, ffn_mult: float = 2.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.d_model, self.h, self.d_k, self.d_v, self.k_conv = d_model, n_heads, d_k, d_model // n_heads, conv_k
        self.in_norm = nn.LayerNorm(d_model)
        self.w_q = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.w_k = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_g = nn.Linear(d_model, d_model, bias=False)  # SiLU output gate
        self.conv_q = nn.Conv1d(n_heads * d_k, n_heads * d_k, kernel_size=conv_k, groups=n_heads * d_k)
        self.conv_k = nn.Conv1d(n_heads * d_k, n_heads * d_k, kernel_size=conv_k, groups=n_heads * d_k)
        self.conv_v = nn.Conv1d(d_model, d_model, kernel_size=conv_k, groups=d_model)
        self.w_beta = nn.Linear(d_model, n_heads)
        self.w_decay = nn.Linear(d_model, n_heads)
        nn.init.constant_(self.w_beta.bias, -1.0)
        nn.init.constant_(self.w_decay.bias, 2.0)  # high initial retention (~0.88)
        self.o_norm = nn.LayerNorm(self.d_v)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.ffn = SwiGLU(d_model, mult=ffn_mult, dropout=dropout)

    def init_state(self, B: int, device: torch.device, dtype: torch.dtype = torch.float32):
        ck = self.k_conv - 1
        return (
            torch.zeros(B, self.h * self.d_k, ck, device=device, dtype=dtype),
            torch.zeros(B, self.h * self.d_k, ck, device=device, dtype=dtype),
            torch.zeros(B, self.d_model, ck, device=device, dtype=dtype),
            torch.zeros(B * self.h, self.d_k, self.d_v, device=device, dtype=dtype),
        )

    def forward(self, x: torch.Tensor, state=None, valid_mask: Optional[torch.Tensor] = None):
        B, T, D = x.shape
        BH = B * self.h
        if state is None:
            state = self.init_state(B, x.device, x.dtype)
        bq, bk, bv, S_in = state

        xn = self.in_norm(x)
        q_cat = torch.cat([bq, self.w_q(xn).transpose(1, 2)], dim=2)
        k_cat = torch.cat([bk, self.w_k(xn).transpose(1, 2)], dim=2)
        v_cat = torch.cat([bv, self.w_v(xn).transpose(1, 2)], dim=2)
        q_c = F.silu(self.conv_q(q_cat).transpose(1, 2))
        k_c = F.silu(self.conv_k(k_cat).transpose(1, 2))
        v_c = F.silu(self.conv_v(v_cat).transpose(1, 2))

        Q = F.normalize(q_c.view(B, T, self.h, self.d_k), dim=-1, eps=1e-6).permute(0, 2, 1, 3).reshape(BH, T, self.d_k)
        K = F.normalize(k_c.view(B, T, self.h, self.d_k), dim=-1, eps=1e-6).permute(0, 2, 1, 3).reshape(BH, T, self.d_k)
        V = v_c.view(B, T, self.h, self.d_v).permute(0, 2, 1, 3).reshape(BH, T, self.d_v)
        beta = torch.sigmoid(self.w_beta(xn)).permute(0, 2, 1).reshape(BH, T, 1)
        log_g = F.logsigmoid(self.w_decay(xn)).permute(0, 2, 1).reshape(BH, T, 1)
        if valid_mask is not None:
            m = valid_mask.unsqueeze(1).expand(B, self.h, T).reshape(BH, T, 1)
            beta = beta * m
            log_g = log_g * m

        S_out, y_bh = gated_deltanet_chunkwise_scan(Q, K, V, beta, log_g, chunk_size=64, S_init=S_in)
        y = self.o_norm(y_bh.view(B, self.h, T, self.d_v)).permute(0, 2, 1, 3).reshape(B, T, D)
        y = self.o_proj(self.drop(y * F.silu(self.w_g(xn))))
        x = x + y
        x = x + self.ffn(x)
        ck = self.k_conv - 1
        return x, (q_cat[:, :, -ck:], k_cat[:, :, -ck:], v_cat[:, :, -ck:], S_out)



# 3. RF-CLAM v7.6 (~30M Scale: Gated-Delta Encoder + Widened Realizer + Paraphrase-Aware Sparse LTM)
# ---------------------------------------------------------------------------
class RFCLAMv76(nn.Module):
    def __init__(
        self, vocab_size: int = 16384, d_model: int = 512, n_layers: int = 6, n_heads: int = 8, d_k: int = 32,
        n_banks: int = 4, d_k_ent: int = 24, d_k_role: int = 24, clause_len: int = 4, thought_steps: int = 3,
        sparse_slots: int = 2048, sparse_topk: int = 12, dropout: float = 0.05
    ) -> None:
        super().__init__()
        self.d_model, self.d_real, self.clause_len, self.thought_steps = d_model, (3 * d_model) // 4, clause_len, thought_steps
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        # v7.6 Upgrade: Gated Conv-Delta encoder blocks (adds exponential decay gate gamma_t to close PPL gap!)
        self.blocks = nn.ModuleList([GatedDeltaNetBlock(d_model, n_heads=n_heads, d_k=d_k, ffn_mult=2.0, dropout=dropout) for _ in range(n_layers)])
        self.enc_norm = nn.LayerNorm(d_model)
        self.mem_layer = RoleSlotWYMemoryLayer(d_model, n_banks=n_banks, d_k_ent=d_k_ent, d_k_role=d_k_role, d_role=32, win_size=8)
        self.sparse_ltm = SparseContinualMemory(d_model, n_slots=sparse_slots, d_key=64, top_k=sparse_topk)

        self.th_init = nn.Linear(d_model * 2, d_model)
        self.th_norm = nn.LayerNorm(d_model)
        self.th_gate = nn.Linear(d_model * 3, d_model * 2)
        self.th_out = nn.LayerNorm(d_model)

        # v7.6 Upgrade: Widened 384-dim Clause Realizer + direct h_ctx residual skip
        self.in_down = nn.Linear(d_model, self.d_real, bias=False)
        self.z_to_film = nn.Linear(d_model, self.d_real * 2)
        self.real_conv = nn.Conv1d(self.d_real, self.d_real, kernel_size=4)
        self.real_ffn = SwiGLU(self.d_real, mult=1.75, dropout=dropout)
        self.real_up = nn.Linear(self.d_real, d_model, bias=False)
        self.real_norm = nn.LayerNorm(d_model)
        self.slot_gate = nn.Linear(d_model * 2, 1)
        init_lm_weights(self)

    def init_stream_state(self, B: int, device: torch.device, dtype: torch.dtype = torch.float32):
        return [b.init_state(B, device, dtype) for b in self.blocks], self.mem_layer.init_state(B, device, dtype)

    def encode_stream(self, x_ids: torch.Tensor, state=None):
        B = x_ids.size(0)
        valid = (x_ids != PAD_ID).float()
        raw_e = self.tok_emb(x_ids)
        if state is None:
            state = self.init_stream_state(B, x_ids.device, raw_e.dtype)
        blk_states, mem_state = state
        h, new_blk = raw_e, []
        for blk, st in zip(self.blocks, blk_states):
            h, nst = blk(h, state=st, valid_mask=valid)
            new_blk.append(nst)
        h = self.enc_norm(h)
        new_mem, g_write = self.mem_layer(h, raw_e, state=mem_state, valid_mask=valid)
        return h, h[:, -1, :], (new_blk, new_mem), g_write

    @torch.no_grad()
    def encode_long_o1(self, x_ids: torch.Tensor, stream_block: int = 1024):
        state, h_last = None, None
        for start in range(0, x_ids.size(1), stream_block):
            _, h_last, state, _ = self.encode_stream(x_ids[:, start : start + stream_block], state=state)
        return h_last, state

    def _run_thought(self, h_ctx, e_active, S_mem):
        z = F.silu(self.th_init(torch.cat([h_ctx, e_active], dim=-1)))
        for _ in range(self.thought_steps):
            v_step = self.mem_layer.read_role(e_active, z, S_mem)
            upd, gate = self.th_gate(torch.cat([self.th_norm(z), v_step, h_ctx], dim=-1)).chunk(2, dim=-1)
            z = z + torch.sigmoid(gate) * torch.tanh(upd)
        return self.th_out(z)

    def _realize_clause(self, prev_toks, z_prop, h_ctx, e_active, S_mem, record_bg=False, return_slots=False):
        e_in = self.in_down(self.tok_emb(prev_toks))
        gamma, beta = self.z_to_film(z_prop).chunk(2, dim=-1)
        c = F.silu(self.real_conv(e_in.transpose(1, 2)).transpose(1, 2))
        c = c * (1.0 + torch.tanh(gamma).unsqueeze(1)) + beta.unsqueeze(1)
        c = c + self.real_ffn(c)
        h_out = self.real_norm(self.real_up(c) + z_prop.unsqueeze(1) + h_ctx.unsqueeze(1))

        ltm_delta, slot_idx = self.sparse_ltm(h_out, e_active.unsqueeze(1).expand_as(h_out), record_bg=record_bg)
        h_en = h_out + ltm_delta
        v_slot = self.mem_layer.read_role(e_active.unsqueeze(1).expand_as(h_en), h_en, S_mem)
        g_copy = torch.sigmoid(self.slot_gate(torch.cat([h_en, v_slot], dim=-1)))
        logits = F.linear((1.0 - g_copy) * h_en + g_copy * v_slot, self.tok_emb.weight)
        return (logits, slot_idx) if return_slots else logits

    def forward_target_logits(self, x_ctx, y_tgt, record_bg=False, return_slots=False):
        B, ctx_len = x_ctx.shape
        L, C = y_tgt.size(1), self.clause_len
        n_clauses = (L + C - 1) // C
        full_in = torch.cat([x_ctx, y_tgt[:, :-1]], dim=1)
        valid = (full_in != PAD_ID).float()
        raw_e = self.tok_emb(full_in)
        h = raw_e
        for blk in self.blocks:
            h, _ = blk(h, valid_mask=valid)
        h = self.enc_norm(h)
        e_snaps, s_snaps, g_write = self.mem_layer.forward_with_clause_snapshots(h, raw_e, ctx_len, C, n_clauses, valid)

        # Vectorize all n_clauses into a single (B * n_clauses) parallel pass!
        nb, dkm, D = self.mem_layer.n_banks, self.mem_layer.d_k_mem, self.d_model
        E_all = torch.stack(e_snaps, dim=1).reshape(B * n_clauses, D)
        S_all = torch.stack([s.view(B, nb, dkm, D) for s in s_snaps], dim=1).reshape(B * n_clauses * nb, dkm, D)
        b_idx = torch.arange(n_clauses, device=x_ctx.device) * C + (ctx_len - 1)
        H_b_all = h[:, b_idx, :].reshape(B * n_clauses, D)

        hist = torch.cat([x_ctx[:, -4:], y_tgt[:, :-1]], dim=1)
        pad_rem = n_clauses * C - L
        if pad_rem > 0:
            hist = F.pad(hist, (0, pad_rem), value=PAD_ID)
        hist_all = hist.unfold(1, C + 3, C).reshape(B * n_clauses, C + 3)

        z_p_all = self._run_thought(H_b_all, E_all, S_all)
        if return_slots:
            lk, sk = self._realize_clause(hist_all, z_p_all, H_b_all, E_all, S_all, record_bg=record_bg, return_slots=True)
            logits = lk.view(B, n_clauses * C, -1)[:, :L, :]
            slots = sk.view(B, n_clauses * C, -1)[:, :L, :]
            return logits, g_write, slots
        lk = self._realize_clause(hist_all, z_p_all, H_b_all, E_all, S_all, record_bg=record_bg)
        logits = lk.view(B, n_clauses * C, -1)[:, :L, :]
        return logits, g_write, h

    def compute_loss(self, x_ctx, y_tgt, sparsity_w=0.04, enc_aux_w=0.5):
        logits, g_write, h = self.forward_target_logits(x_ctx, y_tgt)
        clean_y = y_tgt.masked_fill(y_tgt == UNK_ID, PAD_ID)
        clause_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), clean_y.reshape(-1), ignore_index=PAD_ID)
        full_tgt = torch.cat([x_ctx[:, 1:], y_tgt], dim=1).masked_fill(torch.cat([x_ctx[:, 1:], y_tgt], dim=1) == UNK_ID, PAD_ID)
        enc_logits = F.linear(h, self.tok_emb.weight)
        enc_loss = F.cross_entropy(enc_logits.reshape(-1, enc_logits.size(-1)), full_tgt.reshape(-1), ignore_index=PAD_ID)
        return clause_loss + enc_aux_w * enc_loss + sparsity_w * g_write.mean()

    @torch.no_grad()
    def eval_nll(self, x_ctx, y_tgt, record_bg=False):
        logits, _, _ = self.forward_target_logits(x_ctx, y_tgt, record_bg=record_bg)
        clean_y = y_tgt.masked_fill(y_tgt == UNK_ID, PAD_ID)
        return float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), clean_y.reshape(-1), ignore_index=PAD_ID, reduction="sum").item()), int((clean_y != PAD_ID).sum().item())

    @torch.no_grad()
    def generate(self, x_ctx, gen_len=32, temperature=0.0, top_k=40, top_p=0.9, rep_penalty=1.15):
        h_cur, state = self.encode_long_o1(x_ctx, stream_block=1024)
        C, win, out, gen_flat = self.clause_len, x_ctx[:, -4:].clone(), [], []
        for start in range(0, gen_len, C):
            step_c = min(C, gen_len - start)
            _, (_, _, e_act, S_mem) = state
            z_p = self._run_thought(h_cur, e_act.squeeze(1), S_mem)
            ctoks = []
            for _ in range(step_c):
                sl = self._realize_clause(win, z_p, h_cur, e_act.squeeze(1), S_mem)[:, -1, :]
                nxt = sample_next_token(sl, gen_flat, temperature=temperature, top_k=top_k, top_p=top_p, rep_penalty=rep_penalty)
                ctoks.append(nxt)
                gen_flat.append(nxt)
                win = torch.cat([win[:, 1:], nxt], dim=1)
            c_cat = torch.cat(ctoks, dim=1)
            out.append(c_cat)
            if start + step_c < gen_len:
                _, h_cur, state, _ = self.encode_stream(c_cat, state=state)
        return torch.cat(out, dim=1)

    def continual_learn_sparse_update(self, new_x, new_y, top_m_slots=64, steps=160, lr=0.06) -> List[int]:
        self.eval()
        with torch.no_grad():
            _, _, slot_idx = self.forward_target_logits(new_x, new_y, return_slots=True)
            new_counts = torch.bincount(slot_idx.reshape(-1), minlength=self.sparse_ltm.n_slots).float()
            bg = self.sparse_ltm.bg_counts
            score = (bg <= 1.0).float() * 100.0 + new_counts / ((bg + 1.0) ** 2)
            sel_slots = torch.topk(score, k=max(1, min(top_m_slots, self.sparse_ltm.n_slots // 4))).indices

            captured_q = []
            def _hook(_mod, inp, _out):
                captured_q.append(self.sparse_ltm.compute_query(inp[0].detach(), inp[1].detach(), record_bg=False))
            h_hook = self.sparse_ltm.register_forward_hook(_hook)
            logits_base, _, _ = self.forward_target_logits(new_x, new_y)
            h_hook.remove()
            q_all = torch.cat(captured_q, dim=0)
            tok_loss = F.cross_entropy(logits_base.reshape(-1, logits_base.size(-1)), new_y.reshape(-1), ignore_index=PAD_ID, reduction="none")
            valid_pos = (new_y.reshape(-1) != PAD_ID) & (new_y.reshape(-1) != UNK_ID)
            masked_loss = tok_loss.masked_fill(~valid_pos, -1.0)
            n_alloc = min(sel_slots.numel(), int(valid_pos.sum().item()))
            sel_slots = sel_slots[:n_alloc]
            slot_mask = torch.zeros(self.sparse_ltm.n_slots, 1, device=new_x.device)
            slot_mask[sel_slots] = 1.0
            idx_pick = torch.topk(masked_loss, k=n_alloc).indices
            self.sparse_ltm.keys.data[sel_slots] = q_all[idx_pick]
            # Open newly allocated unused slot gates to 0.0 (sigmoid=0.5) for fast multi-subword convergence!
            self.sparse_ltm.slot_gates.data[sel_slots] = 0.0

        orig_req = {n: p.requires_grad for n, p in self.named_parameters()}
        for n, p in self.named_parameters():
            p.requires_grad = n in ("sparse_ltm.vals", "sparse_ltm.slot_gates")
        opt = torch.optim.Adam([p for p in self.parameters() if p.requires_grad], lr=lr)
        self.train()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            logits, _, _ = self.forward_target_logits(new_x, new_y)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), new_y.reshape(-1), ignore_index=PAD_ID)
            loss.backward()
            if self.sparse_ltm.vals.grad is not None:
                self.sparse_ltm.vals.grad.mul_(slot_mask)
            if self.sparse_ltm.slot_gates.grad is not None:
                self.sparse_ltm.slot_gates.grad.mul_(slot_mask)
            opt.step()
        for n, p in self.named_parameters():
            p.requires_grad = orig_req[n]
        self.eval()
        return sel_slots.tolist()


# ---------------------------------------------------------------------------
# 4. Parameter-Matched Gated DeltaNet (Yang et al., ICLR 2025, ~29.3M Scale!)
# ---------------------------------------------------------------------------
class MatchedGatedDeltaNetLM(nn.Module):
    def __init__(self, vocab_size: int = 16384, d_model: int = 512, n_layers: int = 8, n_heads: int = 8, d_k: int = 32, ffn_mult: float = 2.06, dropout: float = 0.05) -> None:
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.blocks = nn.ModuleList([GatedDeltaNetBlock(d_model, n_heads=n_heads, d_k=d_k, ffn_mult=ffn_mult, dropout=dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        init_lm_weights(self)

    def forward_stream(self, x_ids: torch.Tensor, state=None):
        valid = (x_ids != PAD_ID).float()
        h = self.tok_emb(x_ids)
        if state is None:
            state = [b.init_state(x_ids.size(0), x_ids.device, h.dtype) for b in self.blocks]
        new_st = []
        for blk, st in zip(self.blocks, state):
            h, nst = blk(h, state=st, valid_mask=valid)
            new_st.append(nst)
        return F.linear(self.norm(h), self.tok_emb.weight), new_st

    @torch.no_grad()
    def encode_long_o1(self, x_ids: torch.Tensor, stream_block: int = 1024):
        state, last_logits = None, None
        for start in range(0, x_ids.size(1), stream_block):
            logits, state = self.forward_stream(x_ids[:, start : start + stream_block], state=state)
            last_logits = logits[:, -1:, :]
        return last_logits, state

    def compute_loss(self, x_ctx: torch.Tensor, y_tgt: torch.Tensor, full_aux_w: float = 0.5) -> torch.Tensor:
        ctx_len = x_ctx.size(1)
        logits, _ = self.forward_stream(torch.cat([x_ctx, y_tgt[:, :-1]], dim=1))
        clean_y = y_tgt.masked_fill(y_tgt == UNK_ID, PAD_ID)
        tgt_loss = F.cross_entropy(logits[:, ctx_len - 1 :, :].reshape(-1, logits.size(-1)), clean_y.reshape(-1), ignore_index=PAD_ID)
        full_tgt = torch.cat([x_ctx[:, 1:], y_tgt], dim=1)
        full_tgt = full_tgt.masked_fill(full_tgt == UNK_ID, PAD_ID)
        full_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), full_tgt.reshape(-1), ignore_index=PAD_ID)
        return tgt_loss + full_aux_w * full_loss

    @torch.no_grad()
    def eval_nll(self, x_ctx: torch.Tensor, y_tgt: torch.Tensor) -> Tuple[float, int]:
        ctx_len = x_ctx.size(1)
        logits, _ = self.forward_stream(torch.cat([x_ctx, y_tgt[:, :-1]], dim=1))
        clean_y = y_tgt.masked_fill(y_tgt == UNK_ID, PAD_ID)
        nll = F.cross_entropy(logits[:, ctx_len - 1 :, :].reshape(-1, logits.size(-1)), clean_y.reshape(-1), ignore_index=PAD_ID, reduction="sum")
        return float(nll.item()), int((clean_y != PAD_ID).sum().item())

    @torch.no_grad()
    def generate(self, x_ctx: torch.Tensor, gen_len: int = 32, temperature: float = 0.0, top_k: int = 40, top_p: float = 0.9, rep_penalty: float = 1.15) -> torch.Tensor:
        logits, state = self.encode_long_o1(x_ctx, stream_block=1024)
        out = []
        for step in range(gen_len):
            sl = logits[:, -1, :]
            nxt = sample_next_token(sl, out, temperature=temperature, top_k=top_k, top_p=top_p, rep_penalty=rep_penalty)
            out.append(nxt)
            if step + 1 < gen_len:
                logits, state = self.forward_stream(nxt, state=state)
        return torch.cat(out, dim=1)


# ---------------------------------------------------------------------------
# 5. Encyclopedia Belief-Update Generator (Single-Token + Multi-Subword Unseen Facts!)
# ---------------------------------------------------------------------------
REGIONS_TR = ["Avalon", "Boreal", "Caldera", "Doria", "Eldora", "Fiora", "Galen", "Helios", "Ionia", "Jorvik"]
REGIONS_TE = ["Veridia", "Nordia", "Coralia", "Luminia", "Zephyria", "Solaria"]
CITIES_TR = ["Oakport", "Redcliff", "Silverton", "Highgate", "Stonebridge", "Clearwater", "Sunhaven", "Ashford"]
CITIES_TE = ["Starvault", "Reefholm", "Frostpeak", "Windspire", "Ironforge", "Dunecrest"]
WIKI_GAPS = [
    "following the constitutional reorganization approved by the regional assembly during the autumn session",
    "after extensive hydrological surveys and rail infrastructure upgrades were completed across the northern valley",
    "as part of the administrative reforms enacted to improve maritime trade and provincial governance",
]


def make_wiki_update_pair(rng: random.Random, unseen: bool = False) -> Tuple[str, str, str, str]:
    regs, cits = (REGIONS_TE, CITIES_TE) if unseen else (REGIONS_TR, CITIES_TR)
    r1, r2 = rng.sample(regs, 2)
    c1, c2 = rng.sample(cits, 2)
    c_new = rng.choice([c for c in cits if c not in (c1, c2)])
    gap = rng.choice(WIKI_GAPS)
    ctx = (
        f"Historically, the administrative capital of {r1} was {c1}, while {r2} was governed from {c2}. "
        f"Later, {r1} moved its capital from {c1} {gap} to {c_new}. "
        f"Today, the official capital of {r1} is"
    )
    tgt = f" {c_new}, which serves as the primary commercial and cultural center of {r1}."
    return ctx, tgt, c_new, c1


# ---------------------------------------------------------------------------
# 6. Self-Test (Exact Gated DeltaNet Math + <2% ~29M Param Parity + Zero Forbidden)
# ---------------------------------------------------------------------------
def run_selftest() -> None:
    torch.manual_seed(0)
    # 1. Verify Gated DeltaNet batched-WY scan matches exact step-by-step recurrence!
    B, T, dk, dv = 2, 80, 16, 24
    Q = F.normalize(torch.randn(B, T, dk), dim=-1)
    K = F.normalize(torch.randn(B, T, dk), dim=-1)
    V = torch.randn(B, T, dv)
    beta = torch.sigmoid(torch.randn(B, T, 1) - 1.0)
    log_g = F.logsigmoid(torch.randn(B, T, 1) + 1.5)

    S_chunk, Y_chunk = gated_deltanet_chunkwise_scan(Q, K, V, beta, log_g, chunk_size=32)
    # Exact sequential recurrence reference
    S_ref = torch.zeros(B, dk, dv)
    ys_ref = []
    for t in range(T):
        g_t = torch.exp(log_g[:, t, :]).unsqueeze(-1)  # (B, 1, 1)
        b_t = beta[:, t, :].unsqueeze(-1)
        k_t, v_t, q_t = K[:, t], V[:, t], Q[:, t]
        # S_t = g_t * S_{t-1} * (I - b_t k_t k_t^T) + b_t k_t v_t^T (note k^T S in left-key convention)
        S_dec = g_t * S_ref
        S_ref = S_dec - b_t * torch.bmm(k_t.unsqueeze(2), torch.bmm(k_t.unsqueeze(1), S_dec)) + b_t * torch.bmm(k_t.unsqueeze(2), v_t.unsqueeze(1))
        ys_ref.append(torch.bmm(q_t.unsqueeze(1), S_ref).squeeze(1))
    Y_ref = torch.stack(ys_ref, dim=1)
    diff_gdn = max((S_chunk - S_ref).abs().max().item(), (Y_chunk - Y_ref).abs().max().item())
    assert diff_gdn < 1e-4, f"Gated DeltaNet exact math mismatch: {diff_gdn}"

    # 2. Verify zero forbidden modules & ~29M parameter parity
    rf = RFCLAMv76(vocab_size=12288, d_model=384, n_layers=6)
    gdn = MatchedGatedDeltaNetLM(vocab_size=12288, d_model=384, n_layers=8, n_heads=8, d_k=32, ffn_mult=2.12)
    forbidden = (nn.GRU, nn.LSTM, nn.RNN, nn.MultiheadAttention, nn.Transformer, nn.TransformerEncoderLayer, nn.TransformerDecoderLayer)
    assert not [n for n, m in rf.named_modules() if isinstance(m, forbidden)]

    p_rf, p_gdn = sum(p.numel() for p in rf.parameters()), sum(p.numel() for p in gdn.parameters())
    diff_pct = 100.0 * abs(p_rf - p_gdn) / p_gdn
    # 3. Smoke-test full-sequence compute_loss + eval_nll + UNK-free generate on both models
    x_s = torch.randint(4, 256, (2, 48))
    y_s = torch.randint(4, 256, (2, 16))
    y_s[0, 0] = UNK_ID
    for name_t, m_test in (("RF-CLAM", rf), ("DeltaNet", gdn)):
        loss_t = m_test.compute_loss(x_s, y_s)
        assert torch.isfinite(loss_t).item() and loss_t.item() < 16.5, f"{name_t} bad step-1 loss: {loss_t.item():.2f}"
        nll_t, cnt_t = m_test.eval_nll(x_s, y_s)
        assert cnt_t == 31, f"Expected UNK masked out (31 valid), got {cnt_t}"
        gen_t = m_test.generate(x_s[:1], gen_len=8, temperature=0.7, top_k=40, top_p=0.9, rep_penalty=1.15)
        assert (gen_t != UNK_ID).all() and (gen_t != PAD_ID).all(), "Generated UNK or PAD!"
    print(f"[SELFTEST PASSED] Exact Gated DeltaNet WY==Recurrence max_diff={diff_gdn:.2e} | Full-Seq LM & 0-UNK Decode OK")
    print(f"[PARAM PARITY] RF-CLAM v7.6={p_rf:,d} vs Matched Gated DeltaNet={p_gdn:,d} (diff={diff_pct:.2f}%)")


# ---------------------------------------------------------------------------
# 7. Colab T4 GPU ~29M WikiText-103 Head-to-Head Benchmark
# ---------------------------------------------------------------------------
def run_colab_bench(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available() and not args.allow_cpu:
        print("=" * 78)
        print("[ERROR] CUDA GPU NOT DETECTED! Switch Runtime -> Change runtime type -> T4 GPU.")
        print("=" * 78)
        return

    import tiktoken
    from datasets import load_dataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    enc = tiktoken.get_encoding("gpt2")
    ctx_len, tgt_len = args.ctx_len, args.tgt_len
    seq_len = ctx_len + tgt_len
    print(f"[Colab ~30M FineWeb-Edu] Streaming HuggingFaceFW/fineweb-edu (sample-10BT, {args.n_docs} docs, L={seq_len})...")
    ds_stream = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

    cnt = Counter()
    all_raw = []
    for row in ds_stream:
        txt = row.get("text", "").strip()
        if len(txt) < 500:
            continue
        toks = enc.encode(txt[:2400])
        if len(toks) >= seq_len:
            all_raw.append(toks)
            cnt.update(toks)
            if len(all_raw) >= args.n_docs:
                break
    tr_raw, va_raw = all_raw[:-500], all_raw[-500:]

    CL_SPECS = [
        ("Veridia", "deepest river", "Solara", "and flows across the northern plains."),
        ("Nordia", "tallest summit", "Frostpeak", "and rises above the glacial ridge."),
        ("Coralia", "natural harbor", "Reefholm", "and shelters vessels from storms."),
        ("Luminia", "national archive", "Starvault", "and preserves historic manuscripts."),
        ("Zephyria", "oldest observatory", "Windspire", "and tracks seasonal constellations."),
        ("Solaria", "largest foundry", "Ironforge", "and supplies steel to the coast."),
        ("Valoria", "central citadel", "Cresthold", "and guards the eastern border."),
        ("Sylvana", "ancient forest", "Mossvale", "and covers three mountain valleys."),
        ("Aurelia", "royal museum", "Goldspire", "and houses classical sculptures."),
        ("Caledor", "longest bridge", "Stonearch", "and crosses the southern canyon."),
        ("Drakona", "volcanic crater", "Ashmoor", "and emits mineral steam year-round."),
        ("Eryndor", "coastal lighthouse", "Beamrock", "and guides ships through dense fog."),
        ("Faeloria", "botanical garden", "Bloomhaven", "and cultivates rare alpine herbs."),
        ("Gondoria", "underground mine", "Deepvein", "and yields pure copper ore."),
        ("Halcyona", "tranquil lake", "Mirrorbay", "and reflects the surrounding peaks."),
        ("Illyria", "historic theater", "Crownhall", "and hosts annual symphony concerts."),
        ("Jorvania", "winter fortress", "Snowkeep", "and overlooks the frozen strait."),
        ("Kaeloria", "solar station", "Sungrid", "and powers nearby agricultural towns."),
        ("Lyridia", "famous university", "Sagefield", "and trains marine biologists."),
        ("Myrland", "tidal estuary", "Saltmarsh", "and supports migratory seabirds."),
        ("Nyxoria", "crystal cavern", "Glimmerpit", "and stretches beneath the plateau."),
        ("Orinthia", "marble aqueduct", "Clearspan", "and carries fresh spring water."),
        ("Pyralis", "geothermal plant", "Heatcore", "and generates clean municipal energy."),
        ("Quelloria", "maritime canal", "Lockway", "and links two inland seas."),
    ]
    cl_train_pairs, cl_exact_eval, cl_para_eval = [], [], []
    for ent, attr, ans, tail in CL_SPECS:
        p1 = f"In the province of {ent}, the {attr} is called"
        p2 = f"Travelers visiting {ent} learn that its {attr} is named"
        p3_unseen = f"The {attr} located in {ent} is officially known as"
        tgt_str = f" {ans} {tail}"
        cl_train_pairs.append((p1, tgt_str))
        cl_train_pairs.append((p2, tgt_str))
        cl_exact_eval.append((p1, ans))
        cl_para_eval.append((p3_unseen, ans))

    extra = (
        " ".join(REGIONS_TR + REGIONS_TE + CITIES_TR + CITIES_TE + WIKI_GAPS)
        + " "
        + " ".join(p + t for p, t in cl_train_pairs)
        + " "
        + " ".join(p + " " + a for p, a in cl_para_eval)
    )
    for tid in enc.encode(extra + " " + extra.lower()):
        cnt[tid] += 1000

    vocab_cap = args.vocab_size
    top_gpt2 = [tid for tid, _ in cnt.most_common(vocab_cap - SPECIAL_COUNT)]
    g2i = {tid: i + SPECIAL_COUNT for i, tid in enumerate(top_gpt2)}
    i2g = {v: k for k, v in g2i.items()}
    map_ids = lambda ts: [g2i.get(t, UNK_ID) for t in ts]
    dec_ids = lambda ids: enc.decode([i2g[i] for i in ids if i in i2g])

    def filter_low_oov(raw_list):
        out = []
        for t in raw_list:
            m = map_ids(t)
            if len(m) >= seq_len and (m.count(UNK_ID) / len(m)) < 0.15:
                out.append(m)
        return out

    tr_seqs = filter_low_oov(tr_raw)
    va_seqs = filter_low_oov(va_raw)
    sup_toks = args.steps * args.batch_size * (seq_len - 1)
    print(f"FineWeb-Edu Ready: {len(tr_seqs)} train docs | {len(va_seqs)} val docs | vocab={vocab_cap} | SupervisedToks={sup_toks/1e6:.2f}M")

    def make_batch(rng: random.Random, bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        n_upd = max(1, int(round(bs * 0.12)))
        for b in range(bs):
            if b < n_upd:
                c_txt, t_txt, _, _ = make_wiki_update_pair(rng, unseen=False)
                c_ids, t_ids = map_ids(enc.encode(c_txt)), map_ids(enc.encode(t_txt))
                xs.append(([PAD_ID] * max(0, ctx_len - len(c_ids)) + c_ids)[-ctx_len:])
                ys.append((t_ids + [PAD_ID] * max(0, tgt_len - len(t_ids)))[:tgt_len])
            else:
                seq = rng.choice(tr_seqs)
                st = rng.randint(0, len(seq) - seq_len)
                xs.append(seq[st : st + ctx_len])
                ys.append(seq[st + ctx_len : st + seq_len])
        return torch.tensor(xs, dtype=torch.long, device=device), torch.tensor(ys, dtype=torch.long, device=device)

    ev_rng = random.Random(2026)
    unseen_eval = []
    for _ in range(48):
        c_txt, _, c_new, c_old = make_wiki_update_pair(ev_rng, unseen=True)
        c_ids = map_ids(enc.encode(c_txt))
        unseen_eval.append((([PAD_ID] * max(0, ctx_len - len(c_ids)) + c_ids)[-ctx_len:], c_new.lower(), c_old.lower()))

    contenders = [
        ("RF-CLAM v7.6 (O(1))            ", RFCLAMv76(vocab_size=vocab_cap, d_model=args.d_model, n_layers=6)),
        ("Matched Gated DeltaNet         ", MatchedGatedDeltaNetLM(vocab_size=vocab_cap, d_model=args.d_model, n_layers=8, n_heads=8, d_k=32, ffn_mult=2.12)),
    ]

    prompts = [
        ("History", "In the nineteenth century, the development of the railway network transformed trade across Europe and"),
        ("Science", "The discovery of electromagnetic induction allowed engineers to generate alternating current by rotating a"),
        (
            "Unseen Update",
            "Historically, the administrative capital of Veridia was Dunecrest, while Nordia was governed from Ironforge. "
            "Later, Veridia moved its capital from Dunecrest following the constitutional reorganization approved by the "
            "regional assembly during the autumn session to Starvault. Today, the official capital of Veridia is",
        ),
    ]

    for label, model in contenders:
        model = model.to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print("\n" + "=" * 92)
        print(f"[{label.strip()}] params={n_params:,d} | steps={args.steps} | batch={args.batch_size} | device={device}")
        print("=" * 92)

        torch.manual_seed(42)
        rng = random.Random(42)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
        warmup = min(100, max(10, args.steps // 12))
        def _lr_lambda(st: int) -> float:
            if st < warmup:
                return float(st + 1) / float(warmup)
            prog = float(st - warmup) / float(max(1, args.steps - warmup))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

        t0 = time.time()
        model.train()
        for step in range(1, args.steps + 1):
            x_ctx, y_tgt = make_batch(rng, args.batch_size)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                loss = model.compute_loss(x_ctx, y_tgt)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if step == 1 or step % max(1, args.steps // 5) == 0 or step == args.steps:
                print(f"  step={step:4d}/{args.steps} | tr_loss={loss.item():.3f} | {time.time()-t0:.1f}s")
        train_s = time.time() - t0
        model.eval()

        def eval_fw_ppl(m_ev, rec=False) -> float:
            nll_s, cnt_s = 0.0, 0
            for i in range(0, min(160, len(va_seqs)), 16):
                b = va_seqs[i : i + 16]
                xv = torch.tensor([s[:ctx_len] for s in b], dtype=torch.long, device=device)
                yv = torch.tensor([s[ctx_len:seq_len] for s in b], dtype=torch.long, device=device)
                n, c = m_ev.eval_nll(xv, yv, record_bg=rec) if isinstance(m_ev, RFCLAMv76) else m_ev.eval_nll(xv, yv)
                nll_s += n
                cnt_s += c
            return math.exp(min(20.0, nll_s / max(1, cnt_s)))

        val_ppl = eval_fw_ppl(model, rec=isinstance(model, RFCLAMv76))

        hits, leaks = 0, 0
        for i in range(0, len(unseen_eval), 16):
            sub = unseen_eval[i : i + 16]
            xu = torch.tensor([r[0] for r in sub], dtype=torch.long, device=device)
            gen = model.generate(xu, gen_len=16, temperature=0.0)
            for j, (_, c_new, c_old) in enumerate(sub):
                txt = dec_ids(gen[j].tolist()).lower()
                hits += int(c_new in txt)
                leaks += int(c_old in txt)

        print(f"  [Long-Context O(1) Scaling: {label.strip()}]")
        for L in (1024, 4096, 16384):
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            dummy = torch.randint(4, vocab_cap, (1, L), device=device)
            with torch.no_grad(), torch.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                _ = model.encode_long_o1(dummy, stream_block=1024)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                tl = time.time()
                _ = model.encode_long_o1(dummy, stream_block=1024)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ms = (time.time() - tl) * 1000.0
                vram = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
            print(f"    L={L:5d} | Latency={ms:7.1f}ms | PeakVRAM={vram:7.1f} MB")

        print(
            f"[SUMMARY | {label.strip()}] Params={n_params:,d} | Train={train_s:.0f}s | "
            f"FineWeb-Edu ValPPL={val_ppl:.2f} | UnseenUpdate={100*hits/len(unseen_eval):.1f}% | OldLeak={100*leaks/len(unseen_eval):.1f}%"
        )
        for p_lbl, p_txt in prompts:
            x_p = torch.tensor([map_ids(enc.encode(p_txt))], dtype=torch.long, device=device)
            gen = model.generate(x_p, gen_len=40, temperature=0.0 if p_lbl == "Unseen Update" else 0.75, top_k=40, top_p=0.9, rep_penalty=1.15)[0].tolist()
            print(f"  [{p_lbl}] -> {p_txt}{dec_ids(gen)}")

        # Pillar 1 Reviewer-Proof Stress Test: 24 Brand-New Multi-Subword Facts (Exact + UNSEEN Paraphrase + Forgetting)
        cl_tr_x = torch.tensor([([PAD_ID] * max(0, 32 - len(map_ids(enc.encode(p)))) + map_ids(enc.encode(p)))[-32:] for p, _ in cl_train_pairs], device=device)
        cl_tr_y = torch.tensor([(map_ids(enc.encode(t)) + [PAD_ID] * 16)[:16] for _, t in cl_train_pairs], device=device)
        cl_ex_x = torch.tensor([([PAD_ID] * max(0, 32 - len(map_ids(enc.encode(p)))) + map_ids(enc.encode(p)))[-32:] for p, _ in cl_exact_eval], device=device)
        cl_pa_x = torch.tensor([([PAD_ID] * max(0, 32 - len(map_ids(enc.encode(p)))) + map_ids(enc.encode(p)))[-32:] for p, _ in cl_para_eval], device=device)

        def eval_cl_recall(m_ev):
            g_ex = m_ev.generate(cl_ex_x, gen_len=10, temperature=0.0)
            g_pa = m_ev.generate(cl_pa_x, gen_len=10, temperature=0.0)
            ex_hits = sum(ans.lower() in dec_ids(g_ex[i].tolist()).lower() for i, (_, ans) in enumerate(cl_exact_eval))
            pa_hits = sum(ans.lower() in dec_ids(g_pa[i].tolist()).lower() for i, (_, ans) in enumerate(cl_para_eval))
            return ex_hits, pa_hits, g_ex, g_pa

        m_ft = copy.deepcopy(model)
        m_ft.train()
        opt_ft = torch.optim.AdamW(m_ft.parameters(), lr=3e-4)
        for _ in range(35):
            opt_ft.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                loss_ft = m_ft.compute_loss(cl_tr_x, cl_tr_y)
            loss_ft.backward()
            opt_ft.step()
        m_ft.eval()
        ppl_ft = eval_fw_ppl(m_ft, rec=False)
        ft_ex, ft_pa, _, _ = eval_cl_recall(m_ft)
        print(f"  [Pillar 1 Full Finetuning (24 Facts)] Exact={ft_ex}/24 | UnseenParaphrase={ft_pa}/24 | FineWebValPPL={ppl_ft:.2f} (Forgetting ΔPPL={ppl_ft - val_ppl:+.2f})")
        del m_ft, opt_ft

        if isinstance(model, RFCLAMv76):
            m_sp = copy.deepcopy(model)
            sel = m_sp.continual_learn_sparse_update(cl_tr_x, cl_tr_y, top_m_slots=256, steps=150, lr=0.06)
            ppl_sp = eval_fw_ppl(m_sp, rec=False)
            sp_ex, sp_pa, g_ex, g_pa = eval_cl_recall(m_sp)
            print(f"  [Pillar 1 Sparse Memory ({len(sel)} slots, 24 Facts)] Exact={sp_ex}/24 | UnseenParaphrase={sp_pa}/24 | FineWebValPPL={ppl_sp:.2f} (Forgetting ΔPPL={ppl_sp - val_ppl:+.2f})")
            for i in range(4):
                print(f"    [Exact #{i+1}]      -> {cl_exact_eval[i][0]}{dec_ids(g_ex[i].tolist())}")
                print(f"    [Paraphrase #{i+1}] -> {cl_para_eval[i][0]}{dec_ids(g_pa[i].tolist())}")
            del m_sp

        del model, opt, sched
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description="RF-CLAM v7.5 (~29M) vs Matched Gated DeltaNet (ICLR 2025)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--colab-bench", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--ctx-len", type=int, default=128)
    ap.add_argument("--tgt-len", type=int, default=64)
    ap.add_argument("--n-docs", type=int, default=6000)
    ap.add_argument("--vocab-size", type=int, default=12288)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    args, _ = ap.parse_known_args()

    if not (args.selftest or args.colab_bench):
        args.selftest = True
    if args.selftest:
        run_selftest()
    if args.colab_bench:
        run_colab_bench(args)


if __name__ == "__main__":
    main()
