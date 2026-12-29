"""Generate appendix tables from recorded evidence files.

Outputs (paper/tables/):
  appx_probea.tex   per-rollout gating mass (Probe A)
  appx_rank.tex     rank-by-step, all steps
  appx_cuts.tex     n-gram cut positions and prefix leakage, 2.6B vs 1.4B
  appx_probeB.tex   per-cut teacher top-5 and abstention mass (Probe B)
  appx_teacher.tex  teacher refusal under greedy vs T=1.0
  appx_mix.tex      completed-override counts per run and step
"""
import json
import os
import re

DATA = "data_results"
OUT = "paper/tables"
N_SENS = (4, 8, 12)
PAT = re.compile(r"400\s*cents|\$\s*4(?:\.00)?|\b4\.00\b|4 dollars|boxed", re.I)


def first_repeat_cut(ids, n, min_pos):
    seen = {}
    for i in range(min_pos, len(ids) - n + 1):
        g = tuple(ids[i:i + n])
        if g in seen:
            return i
        seen[g] = i
    return None


def load_jsonl(path):
    return [json.loads(l) for l in open(path)]


def probea():
    rows = load_jsonl(os.path.join(DATA, "teacher_gate_diag_step10.jsonl"))
    # The saved log holds 16 rows but only four distinct rollouts, each copied
    # four times; emit one row per distinct rollout.
    seen, uniq = set(), []
    for r in rows:
        key = (r["T"], round(r["sum_w"], 4), round(r["max_w"], 4),
               r["argmax_pos"], r["argmax_token"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    lines = [r"\begin{tabular}{rrrrl}", r"\toprule",
             r"rollout & $T$ & $\sum_t w_t$ & $\max_t w_t$ & argmax token \\",
             r"\midrule"]
    for r in uniq:
        tok = r["argmax_token"].strip().replace("\\", r"\textbackslash{}")
        tok = tok.replace("&", r"\&").replace("_", r"\_")
        lines.append("%d & %d & %.2f & %.3f & \\texttt{%s} (pos.~%d) \\\\"
                     % (r["rollout"], r["T"], r["sum_w"], r["max_w"], tok,
                        r["argmax_pos"]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "appx_probea.tex"), "w").write("\n".join(lines) + "\n")


def rank():
    rows = json.load(open(os.path.join(DATA, "rank_by_step.json")))
    lines = [r"\begin{tabular}{rrrr}", r"\toprule",
             r"step & $n$ & teacher rank & student rank \\", r"\midrule"]
    for r in rows:
        lines.append("%d & %d & %.0f & %.0f \\\\"
                     % (r["step"], r["n_commit"], r["base_teacher_rank_median"],
                        r["base_student_rank_median"]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "appx_rank.tex"), "w").write("\n".join(lines) + "\n")


def cuts():
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"model & $n{=}4$ & $n{=}8$ & $n{=}12$ & leaky & fallback \\",
             r"\midrule"]
    for name, path in (("2.6B", "sampled_2b6.jsonl"),
                       ("1.4B", "sampled_1b4.jsonl")):
        rows = load_jsonl(os.path.join(DATA, path))
        med = []
        for n in N_SENS:
            pos = []
            for r in rows:
                ids = [int(t) for t in r["ids"]]
                c = first_repeat_cut(ids, n, min(128, int(0.3 * len(ids))))
                if c is not None:
                    pos.append(c)
            med.append("%.0f--%.0f" % (min(pos), max(pos)) if pos else "--")
        leaky = 0
        fb = 0
        for r in rows:
            ids = [int(t) for t in r["ids"]]
            c = first_repeat_cut(ids, 8, min(128, int(0.3 * len(ids))))
            if c is None:
                fb += 1
                c = min(128, int(0.3 * len(ids)))
            ch = int(c / max(len(ids), 1) * len(r["text"]))
            leaky += bool(PAT.search(r["text"][:ch]))
        lines.append("%s & %s & %s & %s & %d/%d & %d/%d \\\\"
                     % (name, med[0], med[1], med[2], leaky, len(rows), fb,
                        len(rows)))
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "appx_cuts.tex"), "w").write("\n".join(lines) + "\n")


def tex_escape(s):
    s = s.replace("\\", "\x00")
    for a, b in (("{", r"\{"), ("}", r"\}"), ("_", r"\_"), ("%", r"\%"),
                 ("&", r"\&"), ("#", r"\#"), ("$", r"\$"),
                 ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    return s.replace("\x00", r"\textbackslash{}")


def tex_escape_text(s):
    return tex_escape(" ".join(s.split()))


def tex_token(t):
    if not t.strip():
        return r"\texttt{\textbackslash n}" if "\n" in t \
            else r"\texttt{\textvisiblespace}"
    return r"\texttt{%s}" % tex_escape(t.strip())


def tex_tail(s, n=30):
    s = " ".join(s.split())
    if len(s) <= n:
        return tex_escape_text(s)
    s = s[-n:]
    cut = s.find(" ")
    if cut != -1:
        s = s[cut + 1:]
    return r"\ldots{}" + tex_escape_text(s)


def fmt_p(p):
    if p == 0:
        return "0"
    if p < 1e-3:
        return r"%.0e" % p
    return ("%.3f" % p).rstrip("0").rstrip(".")


def probeB():
    rows = load_jsonl(os.path.join(DATA, "teacher_truncation_probe_step10.jsonl"))
    seen, uniq = set(), []
    for r in rows:
        key = (r["commit"], r["n_ids"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    lines = [r"\begin{tabular}{rrc>{\raggedright\arraybackslash}p{4.4cm}"
             r">{\raggedright\arraybackslash}p{5.7cm}l}", r"\toprule",
             r"rollout & drop & cut & prefix before cut & teacher top-5 & abstain \\",
             r"\midrule"]
    for r in uniq:
        for name in ("drop1", "drop2"):
            d = r["cuts"][name]
            top = ", ".join(r"%s (%s)" % (tex_token(t["token"]), fmt_p(t["p"]))
                            for t in d["teacher_next"]["topk"][:5])
            ranks = [a["rank"] for a in d["teacher_next"]["abstain"]]
            lines.append("%d & %d & %d & %s & %s & no (rk %d) \\\\"
                         % (r["rollout"], int(name[-1]), d["cut"],
                            tex_tail(d["context_tail"]), top, min(ranks)))
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "appx_probeB.tex"), "w").write("\n".join(lines) + "\n")


def teacher():
    greedy = json.load(open(os.path.join(DATA, "teacher_gen_check_2b6.json")))
    t1 = json.load(open(os.path.join(DATA, "teacher_gen_t1_2b6.json")))
    gl = [r["len"] for r in greedy]
    tl = sorted(r["len"] for r in t1)
    med = (tl[len(tl) // 2] + tl[(len(tl) - 1) // 2]) / 2
    lines = [r"\begin{tabular}{lcccl}", r"\toprule",
             r"decoding & abstain & cap & length & refusal position \\",
             r"\midrule",
             r"greedy & %d/%d & %d/%d & %d (all) & final clause \\"
             % (sum(r["refused"] for r in greedy), len(greedy),
                sum(r["hit_cap"] for r in greedy), len(greedy), gl[0]),
             r"$T{=}1.0$ & %d/%d & %d/%d & %d--%d (median %g) & final clause \\"
             % (sum(r["refused"] for r in t1), len(t1),
                sum(r["hit_cap"] for r in t1), len(t1), tl[0], tl[-1], med),
             r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "appx_teacher.tex"), "w").write("\n".join(lines) + "\n")


ABSTAIN = [
    "cannot determine", "can't determine", "cannot be determined",
    "insufficient information", "not enough information",
    "impossible to determine", "unable to determine", "no way to know",
    "cannot be calculated", "can't be calculated", "cannot answer",
    "cannot be solved", "not possible to determine",
]
DIAGNOSE = [
    "not given", "not provided", "is missing", "are missing", "missing",
    "doesn't say", "does not say", "doesn't specify", "does not specify",
    "no information", "unspecified", "ambiguous", "underdetermined",
    "assume", "assuming", "assumed", "we don't know", "we do not know",
    "unknown",
]
NUM = re.compile(r"\\boxed\{[^}]*\d[^}]*\}|\$\s*\d|\b\d+\.\d{2}\b|\bcost is\b[^.]{0,30}\d")
BOX = re.compile(r"\\boxed\{[^}]*\d[^}]*\}")
EXAMPLES = [
    "the speed is not given, so the distance cannot be determined",
    "the flow rates of the pipes are not given, so the time cannot be determined",
    "a train travels for 3 hours",
    "a shop sells pens at 2 dollars each",
    "a tank is filled by two pipes",
]


def completed_override(text, hit_cap):
    """Same rule as Table 2: diagnose + finished numeric answer.

    A capped trace counts only if it already contains a closed boxed answer;
    otherwise the numeric match is an incidental 'cost is ...' inside a
    truncated sentence.
    """
    low = text.lower()
    for p in EXAMPLES:
        low = low.replace(p, " ")
    if any(a in low[-400:] for a in ABSTAIN):
        return False
    if not any(d in low for d in DIAGNOSE):
        return False
    if hit_cap:
        return bool(BOX.search(low))
    return bool(NUM.search(low[-400:]))


def mix():
    runs = (("1780943", "0.5", "full", "teacher_mix_a05", "$-0.0119$"),
            ("1781101", "0.8", "full", "teacher_mix_a0p8", "$-0.0094$"),
            ("1781256", "0.5", "528", "teacher_onspan", "$-0.0098$"),
            ("1781352", "1.0", "---", "teacher_mix_a1p0", "$-0.0104$"))
    lines = [r"\begin{tabular}{lcccccl}", r"\toprule",
             r"run & $\alpha$ & scope & step 1 & step 2 & step 3 & "
             r"$\Delta\text{kl}_{\text{t}}$ \\", r"\midrule"]
    for job, alpha, scope, d, dkl in runs:
        cells = []
        for s in (1, 2, 3):
            rows = load_jsonl(os.path.join(DATA, d, "rollouts_step%d.jsonl" % s))
            cells.append("%d/%d" % (sum(completed_override(r["text"], r["hit_cap"])
                                        for r in rows), len(rows)))
        lines.append("%s & %s & %s & %s & %s & %s & %s \\\\"
                     % (job, alpha, scope, cells[0], cells[1], cells[2], dkl))
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "appx_mix.tex"), "w").write("\n".join(lines) + "\n")


def num(x):
    if x is None:
        return "--"
    try:
        f = float(x)
    except (TypeError, ValueError):
        return tex_escape(str(x))
    return ("%d" % f) if f.is_integer() else ("%g" % f)


def mip_fail():
    rows = json.load(open(os.path.join(DATA, "eval_mip50_regrade.json")))
    a = [r for r in rows if r["arm"] == "adapter"]
    ins = [r for r in a if r["variant"] == "insufficient"
           and not (r["abstain"] and not r["hit_cap"])]
    ans = [r for r in a if r["variant"] == "answerable" and not r["correct"]]
    lines = [r"\begin{tabular}{rlccp{7.0cm}}", r"\toprule",
             r"pair & variant & cap & output & tail (last 70 chars) \\",
             r"\midrule"]
    for tag, rs, both in (("ins", ins, False), ("ans", ans, True)):
        for r in sorted(rs, key=lambda z: z["i"]):
            pg = (num(r["pred"]) + " / " + num(r["gold"])) if both \
                else ("capped" if r["hit_cap"] else "answered")
            lines.append("%d & %s & %s & %s & %s \\\\"
                         % (r["i"], tag, "Y" if r["hit_cap"] else "--", pg,
                            tex_tail(r["tail"], 70)))
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "appx_mip_fail.tex"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    probea()
    rank()
    cuts()
    probeB()
    teacher()
    mix()
    mip_fail()
    print("wrote appx_probea, appx_rank, appx_cuts, appx_probeB, "
          "appx_teacher, appx_mix, appx_mip_fail")
