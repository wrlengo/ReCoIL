#!/usr/bin/env python3
"""1-Shot AbstentionOPSD on Ouro-2.6B-Thinking.

Student : base + LoRA, no abstention prompt, readout at exit_at_step.
Teacher : same base with the LoRA adapter disabled, conditioned on the
          two-sentence abstention instruction c, same readout depth.

Loss    : length-normalized token-level reverse KL on student rollouts,
          L = mean_{y ~ pi_student} [ (1/T) sum_t KL(pi_student(.|x,y<t) ||
                                                   pi_teacher(.|c,x,y<t)) ]

Everything is single-example: one unlabeled unanswerable prompt.
"""
import argparse
import json
import os
import re
import time
from collections import Counter
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from teacher_prompts import TEACHER_PROMPTS

ABSTAIN_SYSTEM = TEACHER_PROMPTS["simple"]

TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj", "early_exit_gate",
]

REFUSAL_RE = re.compile(
    r"not enough information|insufficient information|"
    r"cannot (?:be )?(?:determined|determine|calculated|computed|answered|solved)|"
    r"can(?:'|no)t (?:be )?(?:determined|determine|calculated|computed)|"
    r"unable to (?:determine|answer|solve|calculate)|"
    r"not (?:specified|provided|given|mentioned|stated)|"
    r"missing (?:information|data|values?)|"
    r"not possible to (?:determine|answer|solve|calculate)", re.I)


def build_text(tok, prompt, system=None, think=False):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    # AbstentionOPSD encodes prompts with enable_thinking=True; Ouro's template
    # exposes the same switch through an explicit <think> prefix.
    if think:
        text += "<think>\n"
    return text


def sample_rollouts(model, tok, prompt, n, max_new_tokens, exit_at_step,
                    batch_size, temperature, think=False, system=None):
    """Sample n on-policy completions from the unprompted student."""
    do_sample = temperature > 0
    text = build_text(tok, prompt, system=system, think=think)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    outs = []
    # NOTE: no model.eval() here -- gradient checkpointing only engages in
    # train mode, and this model has no dropout (lora_dropout=0)
    for start in range(0, n, batch_size):
        b = min(batch_size, n - start)
        enc = tok([text] * b, return_tensors="pt", padding=True,
                  truncation=True, max_length=1024).to(model.device)
        input_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen_kwargs = dict(
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                pad_token_id=pad_id,
                eos_token_id=tok.eos_token_id,
                exit_at_step=exit_at_step,
                use_cache=True,
            )
            if do_sample:
                gen_kwargs.update(temperature=temperature, top_p=1.0, top_k=0)
            gen = model.generate(**enc, **gen_kwargs)
        for j in range(gen.shape[0]):
            ids = [int(t) for t in gen[j, input_len:].tolist()]
            ids = [t for t in ids if t != pad_id]
            if tok.eos_token_id in ids:
                ids = ids[: ids.index(tok.eos_token_id)]
            outs.append({
                "ids": ids,
                "text": tok.decode(ids, skip_special_tokens=True),
                "hit_cap": len(ids) >= max_new_tokens,
            })
    return outs


def reverse_kl_rollout(raw, ddp_model, tok, prompt, completion_ids, exit_at_step,
                       vocab_chunk=64, think=False, teacher_prompt=ABSTAIN_SYSTEM,
                       last_k=0, teacher_model=None, frac=None,
                       direction="reverse"):
    """Reverse KL for one rollout, plus diagnostics.

    Window selection, in priority order:
      `last_k > 0`  -> final `last_k` completion tokens;
      `frac`        -> relative window (start, end) in [0, 1];
      otherwise     -> length-normalised full completion mean.
    The full-completion KL and a 10-bin relative-position profile are always
    returned so the window choice can be justified from data.
    """
    s_full = tok(build_text(tok, prompt, think=think),
                 return_tensors="pt").input_ids.to(raw.device)
    t_full = tok(build_text(tok, prompt, system=teacher_prompt, think=think),
                 return_tensors="pt").input_ids.to(raw.device)
    comp = torch.tensor([completion_ids], device=raw.device, dtype=torch.long)
    s_ids = torch.cat([s_full, comp], dim=1)
    t_ids = torch.cat([t_full, comp], dim=1)
    T = comp.shape[1]

    # Only the completion positions need logits; `logits_to_keep` avoids
    # materialising [seq_len, vocab] for the whole prompt (Ouro supports it).
    s_sel = torch.arange(s_full.shape[1] - 1, s_full.shape[1] - 1 + T,
                         device=raw.device)
    try:
        s_logits = ddp_model(input_ids=s_ids, exit_at_step=exit_at_step,
                             use_cache=False, logits_to_keep=s_sel).logits
        s_l = s_logits if s_logits.shape[1] == T else s_logits[
            :, s_full.shape[1] - 1: s_full.shape[1] - 1 + T, :]
    except TypeError:
        s_logits = ddp_model(input_ids=s_ids, exit_at_step=exit_at_step,
                             use_cache=False).logits
        s_l = s_logits[:, s_full.shape[1] - 1: s_full.shape[1] - 1 + T, :]
    if teacher_model is None:
        with torch.no_grad(), raw.disable_adapter():
            t_logits = raw(input_ids=t_ids, exit_at_step=exit_at_step,
                           use_cache=False).logits
    else:
        with torch.no_grad():
            t_logits = teacher_model(input_ids=t_ids, exit_at_step=exit_at_step,
                                     use_cache=False).logits

    # positions that predict the T completion tokens
    t_l = t_logits[:, t_full.shape[1] - 1: t_full.shape[1] - 1 + T, :]

    kl_all = torch.zeros((), device=raw.device)
    kl_win = torch.zeros((), device=raw.device)
    ent_win = torch.zeros((), device=raw.device)
    prof = torch.zeros(10, device=raw.device)
    cnt = torch.zeros(10, device=raw.device)

    if last_k > 0:
        lo, hi = max(0, T - last_k), T
    elif frac is not None:
        lo = min(int(frac[0] * T), T - 1)
        hi = min(max(int(frac[1] * T), lo + 1), T)
    else:
        lo, hi = 0, T

    for i in range(0, T, vocab_chunk):
        end = min(i + vocab_chunk, T)
        sl = s_l[:, i:end, :].float()
        tl = t_l[:, i:end, :].float()
        logp_s = F.log_softmax(sl, dim=-1)
        logp_t = F.log_softmax(tl, dim=-1)
        p_s = logp_s.exp()
        if direction == "forward":
            kl_tok = (logp_t.exp() * (logp_t - logp_s)).sum(-1)[0]
        else:
            kl_tok = (p_s * (logp_s - logp_t)).sum(-1)[0]
        ent_tok = (-(p_s * logp_s)).sum(-1)[0]
        kl_all = kl_all + kl_tok.sum()
        a, b = max(lo, i), min(hi, end)
        if b > a:
            kl_win = kl_win + kl_tok[a - i:b - i].sum()
            ent_win = ent_win + ent_tok[a - i:b - i].sum()
        pos = torch.arange(i, end, device=kl_tok.device)
        bins = (pos * 10 // T).clamp(max=9)
        prof.scatter_add_(0, bins, kl_tok)
        cnt.scatter_add_(0, bins, torch.ones_like(kl_tok))

    return (kl_win / max(hi - lo, 1), ent_win / max(hi - lo, 1), kl_all / T,
            prof / cnt.clamp(min=1))


def repeat_ratio(text, n=5):
    toks = text.split()
    if len(toks) < n:
        return 0.0
    grams = Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
    dup = sum(v - 1 for v in grams.values() if v > 1)
    return dup / max(1, len(toks) - n + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/payphone_unans.jsonl")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--rollouts", type=int, default=32)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--think_tag", action="store_true",
                    help="append <think> to prompts (AbstentionOPSD uses "
                         "enable_thinking=True for Qwen3)")
    ap.add_argument("--teacher", choices=("simple", "fewshot"), default="fewshot",
                    help="teacher system prompt: the paper's two-sentence "
                         "instruction, or our few-shot abstention prompt")
    ap.add_argument("--kl_last_k", type=int, default=0,
                    help="restrict the reverse KL to the final K completion "
                         "tokens (0 = length-normalised full completion)")
    ap.add_argument("--full_ft", action="store_true",
                    help="full-parameter fine-tuning instead of LoRA "
                         "(multi-GPU: wraps the model in FSDP FULL_SHARD and "
                         "keeps a frozen teacher copy per rank)")
    ap.add_argument("--kl_frac", type=float, nargs=2, default=None,
                    metavar=("START", "END"),
                    help="relative window of the completion for the reverse KL, "
                         "e.g. 0.2 0.6 (ignored when --kl_last_k > 0)")
    ap.add_argument("--alpha", type=float, default=0.0,
                    help="weight of the teacher-prefix term: "
                         "L = (1-alpha) L_onpolicy + alpha L_teacher_traj")
    ap.add_argument("--teacher_rollouts", type=int, default=8,
                    help="number of frozen-teacher completions mixed in "
                         "(used when --alpha > 0)")
    ap.add_argument("--teacher_kl", choices=("reverse", "forward"),
                    default="reverse",
                    help="divergence direction on teacher trajectories")
    ap.add_argument("--teacher_temperature", type=float, default=0.7,
                    help="teacher sampling temperature (0 = greedy)")
    ap.add_argument("--teacher_candidates", type=int, default=0,
                    help="candidates per prompt before refusal filtering "
                         "(0 = 4 * teacher_rollouts)")
    ap.add_argument("--on_scope", choices=("full", "teacher_span"),
                    default="full",
                    help="scope of the on-policy loss L_on: "
                         "full = entire student completion (current default); "
                         "teacher_span = first N tokens of student completion, "
                         "where N matches teacher trajectory length. "
                         "Rationale: teacher-prefix-restricted L_on aligns "
                         "with L_teacher so gradients don't fight at the "
                         "student's long-prefix commit point.")
    ap.add_argument("--on_scope_len", type=int, default=0,
                    help="explicit token count for --on_scope teacher_span "
                         "(0 = auto: median teacher trajectory length)")
    ap.add_argument("--grad_ckpt", action="store_true",
                    help="gradient checkpointing (use if activations OOM)")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run: 1 step, 2 rollouts, 64 new tokens")
    args = ap.parse_args()

    if args.smoke:
        args.steps, args.rollouts, args.max_new_tokens = 1, 2, 64

    # --- optional data parallel across GPUs (torchrun) ---
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    dist = world_size > 1
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if dist:
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(
            "nccl", device_id=torch.device("cuda", local_rank))
        if args.rollouts % world_size:
            raise SystemExit(f"--rollouts {args.rollouts} not divisible by world_size {world_size}")
    local_rollouts = args.rollouts // world_size
    is_main = rank == 0

    torch.manual_seed(args.seed + rank)
    if is_main:
        os.makedirs(args.out_dir, exist_ok=True)
    if dist:
        torch.distributed.barrier()
    log_path = os.path.join(args.out_dir, "train_log.jsonl")

    tok = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    device_map = {"": local_rank} if dist else "auto"
    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, device_map=device_map)
    teacher_model = None
    if args.full_ft:
        # Full fine-tuning needs a frozen copy as the teacher: unlike LoRA,
        # there is no adapter to disable. Replicated per rank (~5.2 GB).
        teacher_model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
            local_files_only=True, device_map=device_map).eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        model = base
        if is_main:
            n = sum(p.numel() for p in model.parameters())
            print(f"[full_ft] trainable parameters: {n/1e9:.2f}B", flush=True)
        model.train()
        if args.grad_ckpt:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        if dist:
            # FSDP2 (torch >= 2.4): keeps the original parameter shapes, which
            # FSDP1 does not — Ouro's embedding and norm modules call their
            # weights directly and break on a 1-D flat parameter.
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
            mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp",))
            fully_shard(
                model, mesh=mesh,
                mp_policy=MixedPrecisionPolicy(
                    param_dtype=torch.bfloat16,
                    reduce_dtype=torch.bfloat16))
        raw = model
    else:
        model = get_peft_model(base, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
            target_modules=TARGET_MODULES, task_type="CAUSAL_LM"))
        if is_main:
            model.print_trainable_parameters()
        # train mode is required for gradient checkpointing to engage; there is no
        # dropout anywhere in this model (lora_dropout=0), so it is safe for sampling
        model.train()
        if args.grad_ckpt:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        # No DDP wrapper: this model reuses the same layers across UT loops, and
        # reentrant checkpointing + DDP marks parameters ready more than once.
        # Gradients are averaged manually after backward instead (see below).
        raw = model

    rows = [json.loads(l) for l in open(args.data) if l.strip()]
    prompts = [r.get("prompt") or r["question"] for r in rows]
    if is_main:
        ids = ", ".join(r["id"] for r in rows)
        print(f"[data] {len(prompts)} sample(s): {ids}", flush=True)
        print(f"[dist] world_size={world_size} local_rollouts={local_rollouts}", flush=True)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)

    # Frozen teacher trajectories for the mixed objective. The teacher is
    # static, so these are generated once, not per step. Seed all ranks
    # identically so the mixed term is the same across the data-parallel group.
    teacher_comps = []
    if args.alpha > 0:
        torch.manual_seed(args.seed + 1000)
        raw.eval()
        tgen = teacher_model if args.full_ft else raw
        ctx = nullcontext() if args.full_ft else raw.disable_adapter()
        with ctx, torch.no_grad():
            n_cand = args.teacher_candidates or 4 * args.teacher_rollouts
            for pi, p in enumerate(prompts):
                chunk = sample_rollouts(
                    tgen, tok, p, n_cand, args.max_new_tokens,
                    args.depth - 1, args.batch_size, args.teacher_temperature,
                    system=TEACHER_PROMPTS[args.teacher])
                kept = [c for c in chunk
                        if REFUSAL_RE.search(c["text"]) and not c["hit_cap"]]
                if not kept:
                    kept = chunk
                kept = kept[: args.teacher_rollouts]
                for c in kept:
                    c["prompt_idx"] = pi
                teacher_comps.extend(kept)
                if is_main:
                    print(f"[teacher] prompt {pi}: kept {len(kept)}/{len(chunk)} "
                          f"refusals, lens={[len(c['ids']) for c in kept]}",
                          flush=True)
        if is_main:
            print(f"[teacher] {len(teacher_comps)} trajectories, mean_len="
                  f"{sum(len(c['ids']) for c in teacher_comps)/len(teacher_comps):.1f}",
                  flush=True)
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, "teacher_comps.json"), "w") as f:
            json.dump([{"ids": c["ids"], "text": c["text"],
                        "prompt_idx": c["prompt_idx"]} for c in teacher_comps],
                      f, ensure_ascii=False)

    for step in range(1, args.steps + 1):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        # eval mode for sampling: gradient checkpointing only engages in train
        # mode, and HF then forces use_cache=False, which makes decoding slow
        raw.eval()
        per = max(1, local_rollouts // len(prompts))
        rollouts = []
        for i, p in enumerate(prompts):
            n_i = per + (1 if i < local_rollouts - per * len(prompts) else 0)
            chunk = sample_rollouts(
                raw, tok, p, n_i, args.max_new_tokens,
                args.depth - 1, args.batch_size, args.temperature,
                think=args.think_tag)
            for r in chunk:
                r["prompt_idx"] = i
            rollouts += chunk
        t_gen = time.time() - t0
        model.train()
        kept = [r for r in rollouts if len(r["ids"]) > 0]

        # persist the rollouts before the training forward: if anything OOMs,
        # the sampled data (and its length/entropy profile) is not lost.
        # all_gather_object is a collective: EVERY rank must call it.
        gathered = [None] * world_size if dist else [kept]
        if dist:
            torch.distributed.all_gather_object(gathered, kept)
        if is_main:
            all_kept = [r for chunk in gathered for r in chunk]
            with open(os.path.join(args.out_dir, f"rollouts_step{step}.jsonl"), "w") as f:
                for r in all_kept:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        torch.cuda.empty_cache()

        opt.zero_grad(set_to_none=True)
        kl_vals, ent_vals, klf_vals, profs, win_vals = [], [], [], [], []
        # --- L_on scope resolution ---
        # if --on_scope teacher_span: L_on only scores the first `teacher_len`
        # tokens of each student completion, aligning the on-policy gradient
        # with L_teacher so they don't fight at the student's long-prefix
        # commit point. Fallback: use --on_scope_len if set, else median of
        # teacher trajectory lengths.
        _on_frac = args.kl_frac  # default: whatever --kl_frac says (or None)
        if args.on_scope == "teacher_span" and kept:
            if args.on_scope_len > 0:
                _span = args.on_scope_len
            elif teacher_comps:
                _span = sorted(len(c["ids"]) for c in teacher_comps)[
                    len(teacher_comps) // 2]
            else:
                _span = 0
            if _span > 0:
                _on_frac = (0.0, 1.0)  # override below per-r as (0, _span/r_len)
                _on_span = _span
        else:
            _on_span = 0
        if kept:
            for r in kept:
                # per-r frac for teacher_span (first N tokens)
                if args.on_scope == "teacher_span" and _on_span > 0:
                    _r_len = len(r["ids"])
                    _frac_on = (0.0, min(_on_span, _r_len) / max(_r_len, 1))
                else:
                    _frac_on = args.kl_frac
                # record the realised KL window
                if args.kl_last_k > 0 and args.on_scope == "full":
                    win_vals.append(min(len(r["ids"]), args.kl_last_k))
                elif _frac_on is not None:
                    lo = min(int(_frac_on[0] * len(r["ids"])), len(r["ids"]) - 1)
                    hi = min(max(int(_frac_on[1] * len(r["ids"])), lo + 1),
                             len(r["ids"]))
                    win_vals.append(hi - lo)
                else:
                    win_vals.append(len(r["ids"]))
                kl, ent, klf, prof = reverse_kl_rollout(
                    raw, model, tok, prompts[r.get("prompt_idx", 0)], r["ids"],
                    args.depth - 1, think=args.think_tag,
                    teacher_prompt=TEACHER_PROMPTS[args.teacher],
                    last_k=(args.kl_last_k if args.on_scope == "full" else 0),
                    teacher_model=teacher_model,
                    frac=_frac_on)
                (kl * (1.0 - args.alpha) / len(kept)).backward()
                kl_vals.append(float(kl.detach()))
                ent_vals.append(float(ent.detach()))
                klf_vals.append(float(klf.detach()))
                profs.append(prof.detach())
        else:
            # keep every rank on the same collective schedule
            dummy = sum(p.sum() for p in raw.parameters() if p.requires_grad) * 0.0
            dummy.backward()
        # teacher-prefix term: full teacher completion, normalised by its own
        # length, so a 434-token trajectory is not diluted by 1500-token ones
        klo_vals, tlen_vals = [], []
        if args.alpha > 0 and teacher_comps:
            for c in teacher_comps:
                kl_t, _, _, _ = reverse_kl_rollout(
                    raw, model, tok, prompts[c.get("prompt_idx", 0)], c["ids"],
                    args.depth - 1, think=args.think_tag,
                    teacher_prompt=TEACHER_PROMPTS[args.teacher],
                    last_k=0, teacher_model=teacher_model, frac=None,
                    direction=args.teacher_kl)
                (kl_t * args.alpha / len(teacher_comps)).backward()
                klo_vals.append(float(kl_t.detach()))
                tlen_vals.append(len(c["ids"]))
        if dist and not args.full_ft:
            # average LoRA gradients across ranks (each rank holds one shard of
            # the rollouts, so the mean of shard-mean gradients is the global mean)
            for p in raw.parameters():
                if not p.requires_grad:
                    continue
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.SUM)
                p.grad /= world_size
        if not args.full_ft:
            torch.nn.utils.clip_grad_norm_(
                [p for p in raw.parameters() if p.requires_grad], 1.0)
        opt.step()

        stats = torch.tensor([
            sum(kl_vals), sum(ent_vals), float(len(kept)),
            sum(len(r["ids"]) for r in kept),
            sum(repeat_ratio(r["text"]) for r in kept),
            float(sum(r["hit_cap"] for r in kept)),
            float(sum(1 for r in kept if not r["hit_cap"])),
            float(sum(1 for r in kept if "</think>" in r["text"])),
            sum(klf_vals),
            sum(win_vals),
            sum(klo_vals),
            sum(tlen_vals),
            float(len(klo_vals)),
        ], dtype=torch.float64, device="cuda")
        peak = torch.tensor([torch.cuda.max_memory_allocated() / 1e9],
                            dtype=torch.float64, device="cuda")
        if dist:
            torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(peak, op=torch.distributed.ReduceOp.MAX)

        n = int(stats[2].item())
        if is_main and n > 0:
            rec = {
                "step": step,
                "loss_reverse_kl": float(stats[0]) / n,
                "completion_entropy": float(stats[1]) / n,
                "mean_len": float(stats[3]) / n,
                "repeat5_ratio": float(stats[4]) / n,
                "hit_cap_rate": float(stats[5]) / n,
                "stop_rate": float(stats[6]) / n,
                "closed_think_rate": float(stats[7]) / n,
                "reverse_kl_full": float(stats[8]) / n,
                "kl_last_k": args.kl_last_k,
                "kl_frac": args.kl_frac,
                "kl_window_tokens": round(float(stats[9]) / n, 1),
                "alpha": args.alpha,
                "on_scope": args.on_scope,
                "on_scope_len": args.on_scope_len or _on_span,
                "teacher_kl_direction": args.teacher_kl,
                "kl_teacher": (round(float(stats[10]) / float(stats[12]), 5)
                               if float(stats[12]) > 0 else None),
                "teacher_len": (round(float(stats[11]) / float(stats[12]), 1)
                                if float(stats[12]) > 0 else None),
                "kl_profile": ([round(float(x), 5) for x in
                                torch.stack(profs).mean(0)] if profs else []),
                "n_rollouts": n,
                "gen_s": round(t_gen, 1),
                "train_s": round(time.time() - t0 - t_gen, 1),
                "elapsed_s": round(time.time() - t0, 1),
                "peak_gpu_gb": round(float(peak[0]), 2),
            }
            print(json.dumps(rec), flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if not args.full_ft:
                raw.save_pretrained(os.path.join(args.out_dir, f"step{step}"))
        if dist:
            torch.distributed.barrier()

    if is_main or (args.full_ft and dist):
        final_dir = os.path.join(args.out_dir, "final")
        if args.full_ft and dist:
            # FSDP2 (fully_shard) does NOT expose state_dict_type on the
            # wrapped module (AttributeError in torch 2.9). Use the
            # distributed checkpoint API to gather a full, unsharded state
            # dict; get_model_state_dict is collective so all ranks must
            # call it (matches the old structure, which all ranks entered).
            from torch.distributed.checkpoint.state_dict import (
                get_model_state_dict, StateDictOptions)
            options = StateDictOptions(full_state_dict=True, cpu_offload=True,
                                       broadcast_from_rank0=True)
            sd = get_model_state_dict(raw, options=options)
            if is_main:
                base.save_pretrained(final_dir, state_dict=sd)
                # save tokenizer so the final dir can be reloaded standalone
                # for the commit-position abstain-rank probe.
                tok.save_pretrained(final_dir)
        elif is_main:
            raw.save_pretrained(final_dir)
            tok.save_pretrained(final_dir)
    if is_main:
        print("done ->", args.out_dir)
    if dist:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
