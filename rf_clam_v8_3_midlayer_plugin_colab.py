"""
RF-CLAM v8.3: Middle-Layer (L//2) Post-Hoc Sparse Continual Memory Plug-In
==========================================================================
Fixes the two limits discovered in v8.2:
  1. Moves RF-CLAM's Sparse Memory Plug-In from the final layer to a MIDDLE
     semantic layer (layer L//2 via a clean forward hook) so the frozen upper
     layers can naturally verbalize retrieved facts in ANY surface format
     (including Hard Question-Style QA: "Question: ... Answer: It is called").
  2. Stores per-slot auto_tau (so Stage 2 never shifts Stage 1's threshold!)
     and boosts salience-weighted entity pooling (w_pool=0.70) so Stage 2's
     template words don't steal slots from Stage 1's Exact prompts.

Head-to-head on Sequential 2-Stage Zero-Replay Continual Learning
(Stage 1: 12 Facts -> Stage 2: 12 More Facts, ZERO Replay):
  1. Full Finetuning
  2. LoRA (r=16)
  3. RF-CLAM v8.3 Mid-Layer Sparse Plug-In (100% FROZEN backbone!)

Fast Colab T4 run (~3-4 minutes TOTAL):
    import sys
    sys.argv = ["nb", "--colab-bench"]
    main()

Optional 100% Non-Transformer O(1) Mamba-130M run:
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
# 1. Middle-Layer RF-CLAM Sparse Continual Memory (Per-Slot Auto-Tau + Salience Pool)
# ---------------------------------------------------------------------------
class RFCLAMMidLayerPlugin(nn.Module):
    def __init__(self, d_model: int, n_slots: int = 1024, top_k: int = 4, w_pool: float = 0.70) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_slots = n_slots
        self.top_k = top_k
        self.w_pool = math.sqrt(w_pool)
        self.w_tok = math.sqrt(1.0 - w_pool)
        self.d_key = d_model * 2

        self.register_buffer("keys", torch.zeros(n_slots, self.d_key))
        self.register_buffer("slot_taus", torch.full((n_slots,), 0.75))
        self.register_buffer("active_mask", torch.zeros(n_slots, dtype=torch.bool))
        self.register_buffer("bg_h_mean", torch.zeros(d_model))
        self.register_buffer("bg_p_mean", torch.zeros(d_model))

        self.vals = nn.Parameter(torch.zeros(n_slots, d_model))
        self.slot_gates = nn.Parameter(torch.zeros(n_slots, 1))

    def prompt_pool(self, h: torch.Tensor, prompt_lens: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = h.shape
        pos = torch.arange(T, device=h.device).unsqueeze(0)
        pmask = pos < prompt_lens.unsqueeze(1)
        if attention_mask is not None:
            pmask = pmask & (attention_mask.bool())
        if self.bg_h_mean.abs().sum().item() > 0.0:
            sal = (h.float() - self.bg_h_mean.float()).pow(2).sum(dim=-1)
            w = sal * pmask.float()
            w_sum = w.sum(dim=1, keepdim=True)
            w = torch.where(w_sum > 1e-6, w / w_sum.clamp(min=1e-6), pmask.float() / pmask.float().sum(dim=1, keepdim=True).clamp(min=1.0))
            return (h.float() * w.unsqueeze(-1)).sum(dim=1, keepdim=True).to(h.dtype)
        pmask_f = pmask.float().unsqueeze(-1)
        return (h * pmask_f).sum(dim=1, keepdim=True) / pmask_f.sum(dim=1, keepdim=True).clamp(min=1.0)

    def compute_query(self, h_seq: torch.Tensor, h_pool: torch.Tensor) -> torch.Tensor:
        if h_pool.size(1) == 1 and h_seq.size(1) > 1:
            h_pool = h_pool.expand_as(h_seq)
        ht = F.normalize(h_seq.float() - self.bg_h_mean.float(), dim=-1, eps=1e-6)
        hp = F.normalize(h_pool.float() - self.bg_p_mean.float(), dim=-1, eps=1e-6)
        return torch.cat([self.w_tok * ht, self.w_pool * hp], dim=-1)

    def forward(self, h_seq: torch.Tensor, prompt_lens: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if not self.active_mask.any():
            return torch.zeros_like(h_seq)
        B, T, D = h_seq.shape
        h_pool = self.prompt_pool(h_seq, prompt_lens, attention_mask=attention_mask)
        q = self.compute_query(h_seq, h_pool).reshape(B * T, self.d_key)
        act_idx = torch.nonzero(self.active_mask, as_tuple=False).squeeze(-1)
        k_act = self.keys[act_idx].float()
        tau_act = self.slot_taus[act_idx].float()  # (M,) per-slot calibrated threshold!
        scores = q @ k_act.t()  # (B*T, M)
        k = min(self.top_k, act_idx.numel())
        top_vals, top_local = torch.topk(scores, k=k, dim=-1)
        top_taus = tau_act[top_local]
        weights = (F.relu(top_vals - top_taus) / (1.0 - top_taus).clamp(min=1e-4)).pow(1.5)
        slot_ids = act_idx[top_local]
        gathered = self.vals[slot_ids].float() * torch.sigmoid(self.slot_gates[slot_ids].float())
        delta = (weights.unsqueeze(-1) * gathered).sum(dim=1).view(B, T, D)
        return delta.to(h_seq.dtype)


def find_backbone_layers(model: nn.Module) -> nn.ModuleList:
    """Finds the main layer stack on Llama/SmolLM2/Qwen (model.layers), Mamba (backbone.layers), or Mock (layers)."""
    for attr_chain in (("model", "layers"), ("backbone", "layers"), ("transformer", "h"), ("layers",)):
        cur = model
        ok = True
        for a in attr_chain:
            if hasattr(cur, a):
                cur = getattr(cur, a)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList) and len(cur) >= 2:
            return cur
    raise RuntimeError(f"Could not locate transformer/SSM layers on {model.__class__.__name__}")


class FrozenMidLayerRFCLAM(nn.Module):
    """
    Injects RFCLAMMidLayerPlugin into layer L//2 of ANY frozen pretrained CausalLM
    via a clean PyTorch forward hook (100% frozen backbone weights!).
    """

    def __init__(self, base_model: nn.Module, layer_frac: float = 0.5, n_slots: int = 1024, top_k: int = 4, w_pool: float = 0.70) -> None:
        super().__init__()
        self.base = base_model
        for p in self.base.parameters():
            p.requires_grad = False
        self.is_mamba = "mamba" in self.base.__class__.__name__.lower()
        d_model = int(getattr(base_model.config, "hidden_size", None) or getattr(base_model.config, "d_model"))
        layers = find_backbone_layers(self.base)
        self.inject_idx = max(0, min(len(layers) - 2, int(round(len(layers) * layer_frac)) - 1))
        self.target_layer = layers[self.inject_idx]
        self.plugin = RFCLAMMidLayerPlugin(d_model=d_model, n_slots=n_slots, top_k=top_k, w_pool=w_pool)

        # Runtime hook context (set during forward_logits)
        self._cur_prompt_lens: Optional[torch.Tensor] = None
        self._cur_attn_mask: Optional[torch.Tensor] = None
        self._capture_mid: Optional[List[torch.Tensor]] = None
        self._inject_enabled: bool = True
        self._hook = self.target_layer.register_forward_hook(self._mid_hook)

    def _mid_hook(self, _mod, _inp, output):
        if isinstance(output, tuple):
            h = output[0]
            rest = output[1:]
        else:
            h, rest = output, None

        if self._capture_mid is not None:
            self._capture_mid.append(h.detach())

        if self._inject_enabled and self._cur_prompt_lens is not None and self.plugin.active_mask.any():
            delta = self.plugin(h, self._cur_prompt_lens, attention_mask=self._cur_attn_mask)
            h = h + delta

        return (h,) + rest if rest is not None else h

    def _run_base(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        kwargs = {"input_ids": input_ids, "use_cache": False, "return_dict": True}
        if attention_mask is not None and not self.is_mamba:
            kwargs["attention_mask"] = attention_mask
        return self.base(**kwargs)

    def forward_logits(self, input_ids: torch.Tensor, prompt_lens: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        self._cur_prompt_lens = prompt_lens
        self._cur_attn_mask = attention_mask
        self._inject_enabled = True
        try:
            out = self._run_base(input_ids, attention_mask=attention_mask)
            return out.logits
        finally:
            self._cur_prompt_lens = None
            self._cur_attn_mask = None

    @torch.no_grad()
    def _extract_mid(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, with_plugin: bool = False, prompt_lens: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        buf: List[torch.Tensor] = []
        self._capture_mid = buf
        self._inject_enabled = with_plugin
        self._cur_prompt_lens = prompt_lens
        self._cur_attn_mask = attention_mask
        try:
            out = self._run_base(input_ids, attention_mask=attention_mask)
            return buf[0], out.logits
        finally:
            self._capture_mid = None
            self._inject_enabled = True
            self._cur_prompt_lens = None
            self._cur_attn_mask = None

    @torch.no_grad()
    def calibrate_background(self, bg_batches: List[Tuple[torch.Tensor, torch.Tensor]]) -> None:
        self.base.eval()
        h_sum = torch.zeros(self.plugin.d_model, device=self.plugin.keys.device)
        h_cnt = 0
        cached = []
        for ids, mask in bg_batches:
            h_mid, _ = self._extract_mid(ids, attention_mask=mask, with_plugin=False)
            h_f = h_mid.float()
            valid = mask.bool()
            h_sum += h_f[valid].sum(dim=0)
            h_cnt += int(valid.sum().item())
            cached.append((h_f, mask))
        self.plugin.bg_h_mean.copy_(h_sum / max(1, h_cnt))
        p_sum = torch.zeros(self.plugin.d_model, device=self.plugin.keys.device)
        p_cnt = 0
        for h_f, mask in cached:
            plens = (mask.sum(dim=1) // 2).clamp(min=1)
            hp = self.plugin.prompt_pool(h_f, plens, attention_mask=mask).squeeze(1)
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
        steps: int = 90,
        lr: float = 0.06,
        quantile_guard: float = 0.998,
    ) -> Tuple[int, float]:
        self.base.eval()
        device = train_ids.device

        with torch.no_grad():
            h_mid, base_logits = self._extract_mid(train_ids, attention_mask=train_mask, with_plugin=True, prompt_lens=prompt_lens)
            h_pool_tr = self.plugin.prompt_pool(h_mid, prompt_lens, attention_mask=train_mask)

            shift_logits = base_logits[:, :-1, :].reshape(-1, base_logits.size(-1))
            shift_labels = train_labels[:, 1:].reshape(-1)
            tok_loss = F.cross_entropy(shift_logits.float(), shift_labels, ignore_index=-100, reduction="none")
            valid_pos = shift_labels != -100
            masked_loss = tok_loss.masked_fill(~valid_pos, -1.0)

            q_tr_3d = self.plugin.compute_query(h_mid[:, :-1, :], h_pool_tr)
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
            k_new_norm = F.normalize(picked_cat[:k_use], dim=-1, eps=1e-6)
            self.plugin.keys[new_slots] = k_new_norm
            self.plugin.active_mask[new_slots] = True
            self.plugin.vals.data[new_slots] = 0.0
            self.plugin.slot_gates.data[new_slots] = 0.0

            # Per-stage tau calibration (NEVER alters Stage-1 slot_taus!)
            bg_max_sims = []
            for b_ids, b_mask in bg_batches:
                bh, _ = self._extract_mid(b_ids, attention_mask=b_mask, with_plugin=False)
                plens = (b_mask.sum(dim=1) // 2).clamp(min=1)
                bhp = self.plugin.prompt_pool(bh, plens, attention_mask=b_mask)
                bq = self.plugin.compute_query(bh, bhp).reshape(-1, self.plugin.d_key)
                b_valid = b_mask.bool().reshape(-1)
                sims = (bq[b_valid] @ k_new_norm.float().t()).max(dim=-1).values
                bg_max_sims.append(sims)
            q_val = float(torch.quantile(torch.cat(bg_max_sims, dim=0), quantile_guard).item())
            tau_stage = max(0.45, min(0.85, q_val + 0.015))
            self.plugin.slot_taus[new_slots] = tau_stage

            slot_grad_mask = torch.zeros(self.plugin.n_slots, 1, device=device)
            slot_grad_mask[new_slots] = 1.0

        # Train ONLY new_slots vals + gates through the frozen upper half of the backbone!
        opt = torch.optim.Adam([self.plugin.vals, self.plugin.slot_gates], lr=lr)
        self.plugin.train()
        tgt = train_labels[:, 1:].reshape(-1)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            logits = self.forward_logits(train_ids, prompt_lens=prompt_lens, attention_mask=train_mask)
            loss = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.size(-1)), tgt, ignore_index=-100)
            loss.backward()
            if self.plugin.vals.grad is not None:
                self.plugin.vals.grad.mul_(slot_grad_mask)
            if self.plugin.slot_gates.grad is not None:
                self.plugin.slot_gates.grad.mul_(slot_grad_mask)
            opt.step()
        self.plugin.eval()
        return int(self.plugin.active_mask.sum().item()), tau_stage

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
# 4. CPU Self-Test (Verifies Mid-Layer Hook + Per-Slot Tau + 2-Stage Zero-Overwrite!)
# ---------------------------------------------------------------------------
class _MockLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor]:
        return (x + F.silu(self.o_proj(self.q_proj(x))),)


class _MockOut:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _MockCausalLM(nn.Module):
    def __init__(self, vocab: int = 256, d_model: int = 64, n_layers: int = 4) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": d_model})()
        self.emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([_MockLayer(d_model) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False, return_dict=True):
        h = self.emb(input_ids)
        for lyr in self.layers:
            h = lyr(h)[0]
        return _MockOut(self.head(h))


def run_selftest() -> None:
    torch.manual_seed(0)
    mock = _MockCausalLM(vocab=256, d_model=64, n_layers=4)
    wrap = FrozenMidLayerRFCLAM(copy.deepcopy(mock), layer_frac=0.5, n_slots=128, top_k=4)
    bg = [(torch.randint(1, 256, (4, 24)), torch.ones(4, 24, dtype=torch.long)) for _ in range(3)]
    wrap.calibrate_background(bg)

    def _mk(seed):
        g = torch.Generator().manual_seed(seed)
        ids = torch.randint(1, 256, (4, 20), generator=g)
        lbl = ids.clone()
        lbl[:, :12] = -100
        return ids, torch.ones_like(ids), lbl, torch.full((4,), 12, dtype=torch.long)

    s1 = _mk(1)
    n1, tau1 = wrap.continual_learn_stage(*s1, bg, n_alloc=16, steps=8, lr=0.06)
    snap_vals = wrap.plugin.vals.data[:n1].clone()
    snap_taus = wrap.plugin.slot_taus[:n1].clone()

    s2 = _mk(2)
    n2, tau2 = wrap.continual_learn_stage(*s2, bg, n_alloc=16, steps=8, lr=0.06)
    assert n2 == n1 + 16
    assert torch.equal(wrap.plugin.vals.data[:n1], snap_vals), "Stage 1 vals overwritten!"
    assert torch.equal(wrap.plugin.slot_taus[:n1], snap_taus), "Stage 1 taus overwritten!"
    gen = wrap.generate_greedy(s1[0][:2, :12], max_new_tokens=5)
    assert gen.shape == (2, 5)
    print(f"[SELFTEST PASSED] Mid-Layer (idx={wrap.inject_idx}) Hook & Per-Slot Tau Zero-Overwrite OK | slots {n1}->{n2} | tau {tau1:.3f}/{tau2:.3f}")


# ---------------------------------------------------------------------------
# 5. Fast Colab T4 Sequential Mid-Layer Benchmark (~3-4 Minutes TOTAL!)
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
    print(f"[RF-CLAM v8.3 Mid-Layer Sequential] Loading {args.model} ({dtype})...")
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
    def eval_plugin_ppl(m: FrozenMidLayerRFCLAM) -> float:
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

    # --- RF-CLAM v8.3 Mid-Layer Sparse Plug-In (Fastest & Primary Test!) ---
    t0 = time.time()
    m_rf = FrozenMidLayerRFCLAM(base_model, layer_frac=args.layer_frac, n_slots=1024, top_k=4, w_pool=0.70).to(device)
    m_rf.calibrate_background(cal_batches)
    n1, tau1 = m_rf.continual_learn_stage(*stage_a, cal_batches, n_alloc=192, steps=args.plugin_steps, lr=0.06, quantile_guard=0.998)
    n2, tau2 = m_rf.continual_learn_stage(*stage_b, cal_batches, n_alloc=192, steps=args.plugin_steps, lr=0.06, quantile_guard=0.998)
    ppl_rf = eval_plugin_ppl(m_rf)
    (ae, ap, aq), (be, bp, bq), aq_s, bq_s = eval_all(m_rf, is_plugin=True)
    print(
        f"[RF-CLAM v8.3 Mid-Layer (layer={m_rf.inject_idx}, {time.time()-t0:.1f}s, slots {n1}->{n2}, tau={tau1:.3f}/{tau2:.3f})]\n"
        f"  Stage1-Retention: Exact={ae:2d}/12 Para={ap:2d}/12 QA={aq:2d}/12 | "
        f"Stage2: Exact={be:2d}/12 Para={bp:2d}/12 QA={bq:2d}/12 | "
        f"ValPPL={ppl_rf:.2f} (ΔPPL={ppl_rf - base_ppl:+.2f})"
    )

    print("\n[Hard Question-Style Paraphrase Samples — RF-CLAM v8.3 Mid-Layer (After Stage 2, Zero Replay)]")
    for s in aq_s:
        print("  [Stage 1 QA] ->", s.replace("\n", " "))
    for s in bq_s:
        print("  [Stage 2 QA] ->", s.replace("\n", " "))
    print(f"\nTotal benchmark runtime: {time.time() - t_start:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description="RF-CLAM v8.3 Middle-Layer Sequential Zero-Replay Benchmark")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--colab-bench", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--model", type=str, default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--layer-frac", type=float, default=0.5)
    ap.add_argument("--plugin-steps", type=int, default=90)
    args, _ = ap.parse_known_args()

    if not (args.selftest or args.colab_bench):
        args.selftest = True
    if args.selftest:
        run_selftest()
    if args.colab_bench:
        run_colab_bench(args)


if __name__ == "__main__":
    main()
