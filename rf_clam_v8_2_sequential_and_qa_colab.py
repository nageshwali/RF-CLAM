"""
RF-CLAM v8.2: Sequential Multi-Stage (Zero-Replay) + Hard QA Paraphrase Stress Test
===================================================================================
Proves true sequential continual learning on a 100% FROZEN pretrained LLM
(default: HuggingFaceTB/SmolLM2-135M; also supports 100% non-Transformer O(1)
Mamba via --model state-spaces/mamba-130m-hf):

  STAGE 1: Learn Batch A (12 brand-new multi-subword facts)
  STAGE 2: Learn Batch B (12 more brand-new facts) with ZERO REPLAY of Batch A!

Compares:
  1. Full Finetuning (Stage 1 -> Stage 2 sequential)
  2. LoRA r=16 (Stage 1 -> Stage 2 sequential)
  3. RF-CLAM v8.2 Plug-In Sparse Memory (Stage 1 freezes its slots -> Stage 2 allocates fresh unused slots!)

Evaluates AFTER Stage 2 on:
  - Batch A Retention: Exact (/12), Unseen Paraphrase (/12), Hard QA Flip (/12)
  - Batch B Learning:  Exact (/12), Unseen Paraphrase (/12), Hard QA Flip (/12)
  - Held-Out FineWeb-Edu ValPPL & Forgetting (ΔPPL)

Fast Colab T4 run (~3 minutes TOTAL):
    import sys
    sys.argv = ["nb", "--colab-bench"]
    main()

100% Non-Transformer O(1) Mamba run:
    sys.argv = ["nb", "--colab-bench", "--model", "state-spaces/mamba-130m-hf"]
    main()
"""

import argparse
import copy
import gc
import math
import time
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. RF-CLAM v8.2 Incremental Plug-In Sparse Memory (Supports Multi-Stage Zero-Replay!)
# ---------------------------------------------------------------------------
class RFCLAMSparseMemoryPlugin(nn.Module):
    def __init__(self, d_model: int, n_slots: int = 1024, top_k: int = 4, w_pool: float = 0.55) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_slots = n_slots
        self.top_k = top_k
        self.w_pool = math.sqrt(w_pool)
        self.w_tok = math.sqrt(1.0 - w_pool)
        self.d_key = d_model * 2

        self.register_buffer("keys", torch.zeros(n_slots, self.d_key))
        self.register_buffer("active_mask", torch.zeros(n_slots, dtype=torch.bool))
        self.register_buffer("bg_h_mean", torch.zeros(d_model))
        self.register_buffer("bg_p_mean", torch.zeros(d_model))
        self.register_buffer("tau", torch.tensor(0.75))

        self.vals = nn.Parameter(torch.zeros(n_slots, d_model))
        self.slot_gates = nn.Parameter(torch.zeros(n_slots, 1))

    def compute_query(self, h_seq: torch.Tensor, h_pool: torch.Tensor) -> torch.Tensor:
        if h_pool.size(1) == 1 and h_seq.size(1) > 1:
            h_pool = h_pool.expand_as(h_seq)
        ht = F.normalize(h_seq.float() - self.bg_h_mean.float(), dim=-1, eps=1e-6)
        hp = F.normalize(h_pool.float() - self.bg_p_mean.float(), dim=-1, eps=1e-6)
        return torch.cat([self.w_tok * ht, self.w_pool * hp], dim=-1)

    def forward(self, h_seq: torch.Tensor, h_pool: torch.Tensor) -> torch.Tensor:
        if not self.active_mask.any():
            return torch.zeros_like(h_seq)
        B, T, D = h_seq.shape
        q = self.compute_query(h_seq, h_pool).reshape(B * T, self.d_key)
        act_idx = torch.nonzero(self.active_mask, as_tuple=False).squeeze(-1)
        k_act = self.keys[act_idx].float()
        scores = q @ k_act.t()
        k = min(self.top_k, act_idx.numel())
        top_vals, top_local = torch.topk(scores, k=k, dim=-1)
        tau_val = float(self.tau.item())
        weights = (F.relu(top_vals - tau_val) / max(1e-4, 1.0 - tau_val)).pow(1.5)
        slot_ids = act_idx[top_local]
        gathered = self.vals[slot_ids].float() * torch.sigmoid(self.slot_gates[slot_ids].float())
        delta = (weights.unsqueeze(-1) * gathered).sum(dim=1).view(B, T, D)
        return delta.to(h_seq.dtype)


class FrozenBackboneWithRFCLAM(nn.Module):
    def __init__(self, base_model: nn.Module, n_slots: int = 1024, top_k: int = 4, w_pool: float = 0.55) -> None:
        super().__init__()
        self.base = base_model
        for p in self.base.parameters():
            p.requires_grad = False
        d_model = int(getattr(base_model.config, "hidden_size", None) or getattr(base_model.config, "d_model"))
        self.plugin = RFCLAMSparseMemoryPlugin(d_model=d_model, n_slots=n_slots, top_k=top_k, w_pool=w_pool)
        self.lm_head = self.base.get_output_embeddings()

    def _extract_hidden(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        with torch.no_grad():
            kwargs = {"input_ids": input_ids, "output_hidden_states": True, "use_cache": False, "return_dict": True}
            if attention_mask is not None and "mamba" not in self.base.__class__.__name__.lower():
                kwargs["attention_mask"] = attention_mask
            out = self.base(**kwargs)
            return out.hidden_states[-1]

    def _prompt_pool(self, h: torch.Tensor, prompt_lens: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = h.shape
        pos = torch.arange(T, device=h.device).unsqueeze(0)
        pmask = pos < prompt_lens.unsqueeze(1)
        if attention_mask is not None:
            pmask = pmask & (attention_mask.bool())
        if self.plugin.bg_h_mean.abs().sum().item() > 0.0:
            sal = (h.float() - self.plugin.bg_h_mean.float()).pow(2).sum(dim=-1)
            w = sal * pmask.float()
            w_sum = w.sum(dim=1, keepdim=True)
            w = torch.where(w_sum > 1e-6, w / w_sum.clamp(min=1e-6), pmask.float() / pmask.float().sum(dim=1, keepdim=True).clamp(min=1.0))
            return (h.float() * w.unsqueeze(-1)).sum(dim=1, keepdim=True).to(h.dtype)
        pmask_f = pmask.float().unsqueeze(-1)
        return (h * pmask_f).sum(dim=1, keepdim=True) / pmask_f.sum(dim=1, keepdim=True).clamp(min=1.0)

    def forward_logits(self, input_ids: torch.Tensor, prompt_lens: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self._extract_hidden(input_ids, attention_mask=attention_mask)
        h_pool = self._prompt_pool(h, prompt_lens, attention_mask=attention_mask)
        return self.lm_head((h + self.plugin(h, h_pool)).to(self.lm_head.weight.dtype))

    @torch.no_grad()
    def calibrate_background(self, bg_batches: List[Tuple[torch.Tensor, torch.Tensor]]) -> None:
        self.base.eval()
        h_sum = torch.zeros(self.plugin.d_model, device=self.plugin.keys.device)
        h_cnt = 0
        cached = []
        for ids, mask in bg_batches:
            h = self._extract_hidden(ids, attention_mask=mask).float()
            valid = mask.bool()
            h_sum += h[valid].sum(dim=0)
            h_cnt += int(valid.sum().item())
            cached.append((h, mask))
        self.plugin.bg_h_mean.copy_(h_sum / max(1, h_cnt))
        p_sum = torch.zeros(self.plugin.d_model, device=self.plugin.keys.device)
        p_cnt = 0
        for h, mask in cached:
            plens = (mask.sum(dim=1) // 2).clamp(min=1)
            hp = self._prompt_pool(h, plens, attention_mask=mask).squeeze(1)
            p_sum += hp.sum(dim=0)
            p_cnt += hp.size(0)
        self.plugin.bg_p_mean.copy_(p_sum / max(1, p_cnt))

    def continual_learn_stage(
        self,
        train_ids: torch.Tensor,
        train_mask: torch.Tensor,
        train_labels: torch.Tensor,
        prompt_lens: torch.Tensor,
        bg_batches: List[Tuple[torch.Tensor, torch.Tensor]],
        n_alloc: int = 192,
        steps: int = 240,
        lr: float = 0.10,
        quantile_guard: float = 0.998,
    ) -> Tuple[int, float]:
        """
        INCREMENTAL stage update (Zero Replay!):
        - Allocates ONLY fresh unused slots (~active_mask).
        - Freezes ALL previously allocated slots via gradient mask so prior stages suffer 0 overwrite!
        - Re-calibrates auto_tau across ALL active slots against FineWeb-Edu background.
        """
        self.base.eval()
        device = train_ids.device

        with torch.no_grad():
            h_tr = self._extract_hidden(train_ids, attention_mask=train_mask)
            h_pool_tr = self._prompt_pool(h_tr, prompt_lens, attention_mask=train_mask)
            base_logits = self.lm_head((h_tr + self.plugin(h_tr, h_pool_tr)).to(self.lm_head.weight.dtype))

            shift_logits = base_logits[:, :-1, :].reshape(-1, base_logits.size(-1))
            shift_labels = train_labels[:, 1:].reshape(-1)
            tok_loss = F.cross_entropy(shift_logits.float(), shift_labels, ignore_index=-100, reduction="none")
            valid_pos = shift_labels != -100
            masked_loss = tok_loss.masked_fill(~valid_pos, -1.0)

            q_tr_3d = self.plugin.compute_query(h_tr[:, :-1, :], h_pool_tr)
            N_ex, Tm1 = q_tr_3d.shape[:2]
            loss_2d = masked_loss.view(N_ex, Tm1)
            k_per_ex = max(1, min(Tm1, n_alloc // max(1, N_ex)))
            picked_keys = []
            for i in range(N_ex):
                v_cnt = int((loss_2d[i] >= 0.0).sum().item())
                ki = min(k_per_ex, v_cnt)
                if ki > 0:
                    ti = torch.topk(loss_2d[i], k=ki).indices
                    picked_keys.append(q_tr_3d[i, ti])
            picked_cat = torch.cat(picked_keys, dim=0)

            free_slots = torch.nonzero(~self.plugin.active_mask, as_tuple=False).squeeze(-1)
            k_use = min(picked_cat.size(0), free_slots.numel())
            new_slots = free_slots[:k_use]
            self.plugin.keys[new_slots] = F.normalize(picked_cat[:k_use], dim=-1, eps=1e-6)
            self.plugin.active_mask[new_slots] = True
            self.plugin.vals.data[new_slots] = 0.0
            self.plugin.slot_gates.data[new_slots] = 0.0

            # Gradient mask: ONLY newly allocated slots update; ALL prior-stage slots stay 100% frozen!
            slot_grad_mask = torch.zeros(self.plugin.n_slots, 1, device=device)
            slot_grad_mask[new_slots] = 1.0

            # Re-calibrate tau across ALL active slots against FineWeb-Edu background
            all_act = torch.nonzero(self.plugin.active_mask, as_tuple=False).squeeze(-1)
            k_act = self.plugin.keys[all_act].float()
            bg_max_sims = []
            for b_ids, b_mask in bg_batches:
                bh = self._extract_hidden(b_ids, attention_mask=b_mask)
                plens = (b_mask.sum(dim=1) // 2).clamp(min=1)
                bhp = self._prompt_pool(bh, plens, attention_mask=b_mask)
                bq = self.plugin.compute_query(bh, bhp).reshape(-1, self.plugin.d_key)
                b_valid = b_mask.bool().reshape(-1)
                sims = (bq[b_valid] @ k_act.t()).max(dim=-1).values
                bg_max_sims.append(sims)
            q_val = float(torch.quantile(torch.cat(bg_max_sims, dim=0), quantile_guard).item())
            tau_cal = max(0.45, min(0.85, q_val + 0.015))
            self.plugin.tau.fill_(tau_cal)

        opt = torch.optim.Adam([self.plugin.vals, self.plugin.slot_gates], lr=lr)
        self.plugin.train()
        h_in = h_tr[:, :-1, :].detach()
        hp_in = h_pool_tr.detach()
        tgt = train_labels[:, 1:].reshape(-1)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            delta = self.plugin(h_in, hp_in)
            logits = self.lm_head((h_in + delta).to(self.lm_head.weight.dtype))
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt, ignore_index=-100)
            loss.backward()
            if self.plugin.vals.grad is not None:
                self.plugin.vals.grad.mul_(slot_grad_mask)
            if self.plugin.slot_gates.grad is not None:
                self.plugin.slot_gates.grad.mul_(slot_grad_mask)
            opt.step()
        self.plugin.eval()
        return int(self.plugin.active_mask.sum().item()), tau_cal

    @torch.no_grad()
    def generate_greedy(self, prompt_ids: torch.Tensor, max_new_tokens: int = 10) -> torch.Tensor:
        self.eval()
        cur = prompt_ids.clone()
        prompt_lens = torch.full((cur.size(0),), cur.size(1), dtype=torch.long, device=cur.device)
        out_toks = []
        for _ in range(max_new_tokens):
            logits = self.forward_logits(cur, prompt_lens=prompt_lens)
            nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            out_toks.append(nxt)
            cur = torch.cat([cur, nxt], dim=1)
        return torch.cat(out_toks, dim=1)


# ---------------------------------------------------------------------------
# 2. Minimal LoRA (Supports Transformers AND Mamba projections!)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / float(r)
        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.randn(r, base_linear.in_features, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(r)))
        self.lora_B = nn.Parameter(torch.zeros(base_linear.out_features, r, device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return base_out + delta.to(base_out.dtype)


def inject_lora(model: nn.Module, r: int = 16, alpha: float = 32.0) -> List[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad = False
    target_keys = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "x_proj", "dt_proj", "gate_proj", "up_proj", "down_proj")
    trainable = []
    for _, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and any(k in child_name for k in target_keys):
                wrapped = LoRALinear(child, r=r, alpha=alpha)
                setattr(mod, child_name, wrapped)
                trainable.extend([wrapped.lora_A, wrapped.lora_B])
    return trainable


# ---------------------------------------------------------------------------
# 3. Two Disjoint 12-Fact Batches (Stage 1 = Batch A, Stage 2 = Batch B) + Hard QA Flip!
# ---------------------------------------------------------------------------
BATCH_A_SPECS = [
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
]

BATCH_B_SPECS = [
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


def build_stage_splits(specs: List[Tuple[str, str, str, str]]):
    train_pairs, exact_eval, para_eval, qa_eval = [], [], [], []
    for ent, attr, ans, tail in specs:
        p1 = f"In the province of {ent}, the {attr} is called"
        p2 = f"Travelers visiting {ent} learn that its {attr} is named"
        p3_para = f"The {attr} located in {ent} is officially known as"
        p4_qa = f"Question: What is the name of {ent}'s {attr}?\nAnswer: It is called"
        tgt = f" {ans} {tail}"
        train_pairs.append((p1, tgt))
        train_pairs.append((p2, tgt))
        exact_eval.append((p1, ans))
        para_eval.append((p3_para, ans))
        qa_eval.append((p4_qa, ans))
    return train_pairs, exact_eval, para_eval, qa_eval


# ---------------------------------------------------------------------------
# 4. CPU Self-Test (Verifies 2-Stage Incremental Zero-Overwrite Slot Freezing!)
# ---------------------------------------------------------------------------
class _MockOut:
    def __init__(self, hidden: torch.Tensor, logits: torch.Tensor) -> None:
        self.hidden_states = (hidden,)
        self.logits = logits


class _MockCausalLM(nn.Module):
    def __init__(self, vocab: int = 256, d_model: int = 64) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": d_model})()
        self.emb = nn.Embedding(vocab, d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def get_output_embeddings(self) -> nn.Module:
        return self.head

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False, use_cache=False, return_dict=True):
        h = self.emb(input_ids) + F.silu(self.o_proj(self.q_proj(self.emb(input_ids))))
        return _MockOut(h, self.head(h))


def run_selftest() -> None:
    torch.manual_seed(0)
    mock = _MockCausalLM(vocab=256, d_model=64)
    wrap = FrozenBackboneWithRFCLAM(copy.deepcopy(mock), n_slots=128, top_k=4)
    bg = [(torch.randint(1, 256, (4, 24)), torch.ones(4, 24, dtype=torch.long)) for _ in range(3)]
    wrap.calibrate_background(bg)

    def _mk(seed):
        g = torch.Generator().manual_seed(seed)
        ids = torch.randint(1, 256, (4, 20), generator=g)
        lbl = ids.clone()
        lbl[:, :12] = -100
        return ids, torch.ones_like(ids), lbl, torch.full((4,), 12, dtype=torch.long)

    s1 = _mk(1)
    n1, tau1 = wrap.continual_learn_stage(*s1, bg, n_alloc=16, steps=10, lr=0.08)
    snap_vals = wrap.plugin.vals.data[:n1].clone()
    snap_gates = wrap.plugin.slot_gates.data[:n1].clone()

    s2 = _mk(2)
    n2, tau2 = wrap.continual_learn_stage(*s2, bg, n_alloc=16, steps=10, lr=0.08)
    assert n2 == n1 + 16, f"Expected incremental slot growth, got {n1} -> {n2}"
    assert torch.equal(wrap.plugin.vals.data[:n1], snap_vals), "Stage 1 vals were overwritten in Stage 2!"
    assert torch.equal(wrap.plugin.slot_gates.data[:n1], snap_gates), "Stage 1 gates were overwritten in Stage 2!"
    print(f"[SELFTEST PASSED] 2-Stage Zero-Overwrite Verified | slots {n1}->{n2} | tau {tau1:.3f}->{tau2:.3f}")


# ---------------------------------------------------------------------------
# 5. Fast Colab T4 Sequential Benchmark (~3-4 Minutes TOTAL!)
# ---------------------------------------------------------------------------
def run_colab_bench(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available() and not args.allow_cpu:
        print("=" * 78)
        print("[ERROR] CUDA GPU NOT DETECTED! Switch Runtime -> Change runtime type -> T4 GPU.")
        print("=" * 78)
        return

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cpu":
        dtype = torch.float32

    t_start = time.time()
    print(f"[RF-CLAM v8.2 Sequential Zero-Replay] Loading {args.model} ({dtype})...")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    base_model.eval()
    is_mamba = "mamba" in base_model.__class__.__name__.lower()
    print(f"Loaded {args.model} | params={sum(p.numel() for p in base_model.parameters()):,d} | mamba={is_mamba} | device={device}")

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    fw_docs = []
    for row in ds:
        txt = row.get("text", "").strip()
        if len(txt) >= 600:
            fw_docs.append(txt[:1600])
            if len(fw_docs) >= 144:
                break

    def make_fw_batches(docs: List[str], bs: int = 8, max_len: int = 192):
        out = []
        for i in range(0, len(docs), bs):
            enc = tok(docs[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            out.append((enc["input_ids"].to(device), enc["attention_mask"].to(device)))
        return out

    cal_batches = make_fw_batches(fw_docs[:64], bs=8, max_len=192)
    val_batches = make_fw_batches(fw_docs[64:], bs=8, max_len=192)

    def encode_train_pairs(pairs):
        ids_l, lbl_l, plens = [], [], []
        for p_txt, t_txt in pairs:
            p_ids = tok.encode(p_txt, add_special_tokens=False)
            t_ids = tok.encode(t_txt, add_special_tokens=False)
            ids_l.append(p_ids + t_ids)
            lbl_l.append([-100] * len(p_ids) + t_ids)
            plens.append(len(p_ids))
        mt = max(len(x) for x in ids_l)
        ids = torch.full((len(ids_l), mt), tok.pad_token_id, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        lbl = torch.full_like(ids, -100)
        for i, (s, l) in enumerate(zip(ids_l, lbl_l)):
            ids[i, : len(s)] = torch.tensor(s, device=device)
            mask[i, : len(s)] = 1
            lbl[i, : len(l)] = torch.tensor(l, device=device)
        return ids, mask, lbl, torch.tensor(plens, dtype=torch.long, device=device)

    tr_a_pairs, ex_a, pa_a, qa_a = build_stage_splits(BATCH_A_SPECS)
    tr_b_pairs, ex_b, pa_b, qa_b = build_stage_splits(BATCH_B_SPECS)
    stage_a = encode_train_pairs(tr_a_pairs)
    stage_b = encode_train_pairs(tr_b_pairs)

    def hf_forward(m, ids, mask):
        kwargs = {"input_ids": ids, "use_cache": False, "return_dict": True}
        if not is_mamba:
            kwargs["attention_mask"] = mask
        return m(**kwargs)

    @torch.no_grad()
    def eval_hf_ppl(m) -> float:
        m.eval()
        nll, cnt = 0.0, 0
        for b_ids, b_mask in val_batches:
            out = hf_forward(m, b_ids, b_mask)
            sl = out.logits[:, :-1, :].float()
            tl = b_ids[:, 1:].masked_fill(b_mask[:, 1:] == 0, -100)
            nll += float(F.cross_entropy(sl.reshape(-1, sl.size(-1)), tl.reshape(-1), ignore_index=-100, reduction="sum").item())
            cnt += int((tl != -100).sum().item())
        return math.exp(min(20.0, nll / max(1, cnt)))

    @torch.no_grad()
    def eval_plugin_ppl(m: FrozenBackboneWithRFCLAM) -> float:
        m.eval()
        nll, cnt = 0.0, 0
        for b_ids, b_mask in val_batches:
            plens = (b_mask.sum(dim=1) // 2).clamp(min=1)
            sl = m.forward_logits(b_ids, prompt_lens=plens, attention_mask=b_mask)[:, :-1, :].float()
            tl = b_ids[:, 1:].masked_fill(b_mask[:, 1:] == 0, -100)
            nll += float(F.cross_entropy(sl.reshape(-1, sl.size(-1)), tl.reshape(-1), ignore_index=-100, reduction="sum").item())
            cnt += int((tl != -100).sum().item())
        return math.exp(min(20.0, nll / max(1, cnt)))

    @torch.no_grad()
    def eval_split(m, split_items, is_plugin=False):
        m.eval()
        hits, samples = 0, []
        for idx, (p_txt, ans) in enumerate(split_items):
            pids = torch.tensor([tok.encode(p_txt, add_special_tokens=False)], dtype=torch.long, device=device)
            if is_plugin:
                gen = m.generate_greedy(pids, max_new_tokens=10)[0].tolist()
            else:
                out = m.generate(pids, max_new_tokens=10, do_sample=False, pad_token_id=tok.pad_token_id)
                gen = out[0, pids.size(1) :].tolist()
            txt = tok.decode(gen, skip_special_tokens=True)
            hits += int(ans.lower() in txt.lower())
            if idx < 2:
                samples.append(f"{p_txt}{txt}")
        return hits, samples

    def eval_all(m, is_plugin=False):
        ae, _ = eval_split(m, ex_a, is_plugin)
        ap, _ = eval_split(m, pa_a, is_plugin)
        aq, aq_s = eval_split(m, qa_a, is_plugin)
        be, _ = eval_split(m, ex_b, is_plugin)
        bp, _ = eval_split(m, pa_b, is_plugin)
        bq, bq_s = eval_split(m, qa_b, is_plugin)
        return (ae, ap, aq), (be, bp, bq), aq_s, bq_s

    base_ppl = eval_hf_ppl(base_model)
    print("\n" + "=" * 96)
    print(f"[BASE PRETRAINED: {args.model}] FineWeb-Edu ValPPL = {base_ppl:.2f} | Stage 1 (12 Facts) -> Stage 2 (12 Facts, ZERO REPLAY)")
    print("=" * 96)

    # --- 1. Full Finetuning (Stage 1 -> Stage 2, Zero Replay) ---
    t0 = time.time()
    m_ft = copy.deepcopy(base_model).float()
    for st_ids, st_mask, st_lbl, _ in (stage_a, stage_b):
        m_ft.train()
        opt = torch.optim.AdamW(m_ft.parameters(), lr=5e-5, weight_decay=0.01)
        for _ in range(args.ft_steps):
            opt.zero_grad(set_to_none=True)
            out = hf_forward(m_ft, st_ids, st_mask)
            loss = F.cross_entropy(out.logits[:, :-1, :].reshape(-1, out.logits.size(-1)), st_lbl[:, 1:].reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_ft.parameters(), 1.0)
            opt.step()
    m_ft = m_ft.to(dtype)
    ppl_ft = eval_hf_ppl(m_ft)
    (ae, ap, aq), (be, bp, bq), _, _ = eval_all(m_ft, is_plugin=False)
    print(
        f"[1. Full FT Sequential ({time.time()-t0:.1f}s)] "
        f"Stage1-Retention: Exact={ae:2d}/12 Para={ap:2d}/12 QA={aq:2d}/12 | "
        f"Stage2: Exact={be:2d}/12 Para={bp:2d}/12 QA={bq:2d}/12 | "
        f"ValPPL={ppl_ft:.2f} (ΔPPL={ppl_ft - base_ppl:+.2f})"
    )
    del m_ft
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --- 2. LoRA r=16 (Stage 1 -> Stage 2, Zero Replay) ---
    if is_mamba:
        print("[2. LoRA r=16 Sequential] Skipped for MambaForCausalLM (HF MambaMixer accesses x_proj.weight directly).")
    else:
        t0 = time.time()
        m_lr = copy.deepcopy(base_model)
        lora_params = inject_lora(m_lr, r=16, alpha=32.0)
        for st_ids, st_mask, st_lbl, _ in (stage_a, stage_b):
            m_lr.train()
            opt = torch.optim.AdamW(lora_params, lr=5e-4, weight_decay=0.01)
            for _ in range(args.lora_steps):
                opt.zero_grad(set_to_none=True)
                out = hf_forward(m_lr, st_ids, st_mask)
                loss = F.cross_entropy(out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1)), st_lbl[:, 1:].reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()
        ppl_lr = eval_hf_ppl(m_lr)
        (ae, ap, aq), (be, bp, bq), _, _ = eval_all(m_lr, is_plugin=False)
        print(
            f"[2. LoRA r=16 Sequential ({time.time()-t0:.1f}s)] "
            f"Stage1-Retention: Exact={ae:2d}/12 Para={ap:2d}/12 QA={aq:2d}/12 | "
            f"Stage2: Exact={be:2d}/12 Para={bp:2d}/12 QA={bq:2d}/12 | "
            f"ValPPL={ppl_lr:.2f} (ΔPPL={ppl_lr - base_ppl:+.2f})"
        )
        del m_lr
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # --- 3. RF-CLAM v8.2 Incremental Sparse Plug-In (Stage 1 freezes slots -> Stage 2 allocates fresh slots!) ---
    t0 = time.time()
    m_rf = FrozenBackboneWithRFCLAM(base_model, n_slots=1024, top_k=4, w_pool=0.55).to(device)
    m_rf.calibrate_background(cal_batches)
    n1, tau1 = m_rf.continual_learn_stage(*stage_a, cal_batches, n_alloc=192, steps=240, lr=0.10, quantile_guard=0.998)
    n2, tau2 = m_rf.continual_learn_stage(*stage_b, cal_batches, n_alloc=192, steps=240, lr=0.10, quantile_guard=0.998)
    ppl_rf = eval_plugin_ppl(m_rf)
    (ae, ap, aq), (be, bp, bq), aq_s, bq_s = eval_all(m_rf, is_plugin=True)
    print(
        f"[3. RF-CLAM v8.2 Sequential ({time.time()-t0:.1f}s, slots {n1}->{n2}, tau={tau2:.3f})] "
        f"Stage1-Retention: Exact={ae:2d}/12 Para={ap:2d}/12 QA={aq:2d}/12 | "
        f"Stage2: Exact={be:2d}/12 Para={bp:2d}/12 QA={bq:2d}/12 | "
        f"ValPPL={ppl_rf:.2f} (ΔPPL={ppl_rf - base_ppl:+.2f})"
    )

    print("\n[Hard Question-Style Paraphrase Samples — RF-CLAM v8.2 (After Stage 2, Zero Replay)]")
    for s in aq_s:
        print("  [Stage 1 QA] ->", s.replace("\n", " "))
    for s in bq_s:
        print("  [Stage 2 QA] ->", s.replace("\n", " "))
    print(f"\nTotal benchmark runtime: {time.time() - t_start:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description="RF-CLAM v8.2 Sequential Zero-Replay + Hard QA Benchmark")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--colab-bench", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--model", type=str, default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--ft-steps", type=int, default=35)
    ap.add_argument("--lora-steps", type=int, default=55)
    args, _ = ap.parse_known_args()

    if not (args.selftest or args.colab_bench):
        args.selftest = True
    if args.selftest:
        run_selftest()
    if args.colab_bench:
        run_colab_bench(args)


if __name__ == "__main__":
    main()
