"""Fill paper 4's numbers from the logs; refuses to finish while one is missing (or prints them as ?? with --draft)"""
import json, re, sys, math
from pathlib import Path; from places import ROOT; HERE = Path(__file__).resolve().parent; N = str(ROOT / "paper/paper4_data") + "/"; DRAFT = "--draft" in sys.argv; rows = lambda f: [json.loads(l) for l in open(N + f)]; log = lambda f: open(N + "logs/" + f + ".log", errors="replace").read()
V = {}; missing = []
def need(k, f):
    try: V[k] = f()
    except Exception as e: missing.append(f"{k}: {type(e).__name__} {e}"); V[k] = "??"
C = [r for r in rows("capacity.jsonl") if r["model"].startswith("Smol") and r["teacher"] == "shown"]; cap = lambda n, c: [r for r in C if r["passages"] == n and r["config"] == c][-1]
L = rows("capacity_lines.jsonl"); lin = lambda m, n, c: [r for r in L if r["model"].startswith(m) and r["passages"] == n and r["config"] == c][-1]
D = rows("depth_small.jsonl") if __import__("os").path.exists(N + "depth_small.jsonl") else []; T = [r for r in rows("train_small.jsonl") if r.get("seed", 1) == 1]; T2 = [r for r in rows("train_small.jsonl") if r.get("seed") == 2]; A = rows("ask.jsonl"); CH = rows("chain.jsonl"); P = json.load(open(N + "passages.json"))
pc = lambda x, d=1: f"{100*x:.{d}f}%"
def half(pts):                                 # where a falling share crosses one half, between two sizes, on a log scale
    pts = sorted(pts)
    for (a, x), (b, y) in zip(pts, pts[1:]):
        if x >= .5 > y: return math.exp(math.log(a) + (math.log(b)-math.log(a))*(x-.5)/(x-y))
    raise ValueError("no crossing")
need("t32", lambda: f"{cap(32,'r576')['tokens_text']:,}")
for k, n, c in (("f16q", 16, "m384"), ("f32h", 32, "m768"), ("f64f", 64, "r576")): need(k, lambda: pc(cap(n, c)["tokens_right"]))
def cell(r, n): s = r['tokens_right']; return f"{r['exact']}" if r['exact'] == n else f"{r['exact']} ({pc(s, 2 if s > .9995 else 1)})"
def table1():
    out = ["| Passages | Tokens of text | All units | Half | A quarter | Rank 256 | Rank 128 | Rank 64 |", "|------|------|----------|---------|---------|---------|--------|---------|"]
    for n in (16, 32, 64, 128): out.append(f"| {n} | {cap(n,'r576')['tokens_text']:,} | " + " | ".join(cell(cap(n,c), n) for c in ("r576", "m768", "m384", "r256", "r128", "r64")) + " |")
    return "\n".join(out)
need("table1", table1); need("rank64", lambda: f"{cap(16,'r64')['tokens_text']/64:.0f} tokens per unit"); need("e32", lambda: f"{cap(32,'s0')['exact']} (blocks 1, 3, 5, …) and {cap(32,'s1')['exact']} (blocks 2, 4, 6, …)"); need("h32", lambda: cap(32, "m768")["exact"])
for m, a in (("GPT-1", "g"), ("SmolLM2", "s")):
    c = "r768" if a == "g" else "r576"
    for n in (300, 400): need(f"{a}{n}", lambda: lin(m, n, c)["exact"])
    need("line", lambda: json.load(open(N + "lines.json"))[0][1].replace(" .", "."))
sm = lambda b, rule: half([(r["facts"], r["share"]) for r in D if r["blocks"] == b and r["rule"] == rule])
need("d4", lambda: f"{sm(4,'own'):.0f}"); need("d8", lambda: f"{sm(8,'own'):.0f}"); need("ratio", lambda: f"{sm(8,'own')/sm(4,'own'):.1f}"); need("t50", lambda: f"{min(sm(4,'teacher'), sm(8,'teacher')):.0f} to {max(sm(4,'teacher'), sm(8,'teacher')):.0f}")
def tr(b, n, rule, u=None): x = [r for r in T if r["layers"] == b and r["facts"] == n and r["rule"] == rule and (u is None or r.get("updates") == u)]; return max(x, key=lambda r: r.get("updates", 0))
eq = lambda b, n, rule: [r for r in D if r["blocks"] == b and r["facts"] == n and r["rule"] == rule][0]
def table2():
    out = ["| Method | Blocks read | 4 blocks: 96 facts | 192 facts | 384 facts | 8 blocks: 96 facts | 192 facts | 384 facts |", "|----------|----------------|------|------|------|------|------|------|"]
    for name, r in (("the blocks below (v5)", "own"), ("the teacher (v4.6)", "teacher")): out.append(f"| Training | {name} | " + " | ".join(str(tr(b, n, r)["exact"]) for b in (4, 8) for n in (96, 192, 384)) + " |")
    for name, r in (("the blocks below (v5)", "own"), ("the teacher (v4.6)", "teacher")): out.append(f"| Equation | {name} | " + " | ".join(f"{sum(eq(b, n, r)['exact'])/3:.0f}" if n < 384 else "not run" for b in (4, 8) for n in (96, 192, 384)) + " |")
    out.append("| *End-to-end* | *whole model* | " + " | ".join(f"*{tr(b, n, 'e2e')['exact']}*" if any(r["layers"] == b and r["facts"] == n and r["rule"] == "e2e" for r in T) else "*not run*" for b in (4, 8) for n in (96, 192, 384)) + " |"); return "\n".join(out)
need("table2", table2)
good = [p for p in P if p["right"]]; V["nright"] = len(good); V["nout"] = len(P)-len(good); need("lib_tok", lambda: f"{sum(p['tokens'] for p in good):,}"); need("lib_ok", lambda: re.search(r"RECITED (\d+) of (\d+)", log("lib_recite"))[1]); need("lib_n", lambda: re.search(r"RECITED (\d+) of (\d+)", log("lib_recite"))[2])
w = lambda i: re.search(r"right memory chosen (\d+) of \d+ .*own memory (-[\d.]+), best other (-[\d.]+)", log("lib_whose"))[i]; need("whose1", lambda: w(1)); need("whose", lambda: re.search(r"right memory chosen (\d+) of", log("lib_whose2"))[1]); need("own_p", lambda: f"{math.exp(float(w(2))):.2f}"); need("oth_p", lambda: f"{math.exp(float(w(3))):.2f}")
f = lambda name: list(map(int, re.search(rf"FIND {name} \| passage first (\d+) among first 3 (\d+) among first 10 (\d+) of (\d+)", log("lib_find")).groups())); need("_fr", lambda: f("recited")); need("_ft", lambda: f("true")); need("nq", lambda: V["_fr"][3])
g = lambda name: int(re.search(rf"READ {re.escape(name)} (\d+) of", log("lib_read"))[1]); need("_none", lambda: int(re.search(r"READ without any text (\d+) of", log("lib_read"))[1]))
def table3():
    n = V["nq"]; a, b = V["_fr"], V["_ft"]
    return "\n".join(["| Step | From the memories | With the true texts |", "|------------------------|------------|------------|", f"| Recited word for word | {V['lib_ok']} of {V['lib_n']} | |", f"| Right memory chosen: surest start | {V['whose1']} of {V['lib_n']} | |", f"| Right memory chosen: likeliest request | {V['whose']} of {V['lib_n']} | |", f"| Right passage found first, for a question | {a[0]} of {n} | {b[0]} of {n} |", f"| Right passage among the first ten | {a[2]} of {n} | {b[2]} of {n} |", f"| Question answered, right passage given | {g('right passage, recited')} of {n} | {g('right passage, true text')} of {n} |", f"| Question answered, passage found by the model | {g('found among all, recited')} of {n} | {g('found among all, true texts')} of {n} |", f"| Question answered without any text | {V['_none']} of {n} | |"])
need("table3", table3)
def table4():
    out = ["| Questions taught per passage | Asked by first words: recited | By a taught question: right text | By a new question: right text | By a new question: another text |", "|---|---|---|---|---|"]
    for k in (0, 1, 2, 4): R = [r for r in A if r["K"] == k and r["group"] in (0, 1)]; assert len(R) == 2, (k, len(R)); s = lambda x: sum(r[x] for r in R); out.append(f"| {k} | {s('first_words')} | {s('taught_text') if k else 'none taught'} | {s('new_text')} | {s('new_other')} |"); V["n4"], V["o4"], V["te"] = s("new_text"), s("new_other"), s("taught_exact")
    return "\n".join(out)
need("table4", table4)
one = [r for r in CH if r["memories"] == 1][-1]; two = [r for r in CH if r["memories"] == 2][-1]
def table5():
    a = re.search(r"recited word for word (\d+); tokens right ([\d.]+)", log("q9_solve1")); b = [int(x) for x in re.findall(r"recited word for word (\d+)", log("q9_solve2"))]
    return "\n".join(["| Memories | Rank | Parts right, each asked with its true key | Tokens right | Chain: words right of 1,978 | Identical to the source |", "|---|---|---|---|---|---|", f"| 1 | {one['rank']} | {a[1]} of 46 | {pc(float(a[2]))} | {one['words_right']:,} | no |", f"| 2 | {two['rank']} | {sum(b)} of 46 | 100% | {two['words_right']:,} | {'yes' if two['identical'] else 'no'} |"])
need("table5", table5); need("q_tok", lambda: f"{int(re.search(r'(\d+) tokens; two parts', log('q9_parts'))[1]):,}")
c = lambda file, name, lang: re.search(rf"^{re.escape(name)}\s+English tokens right ([\d.]+).*?Quijote tokens right ([\d.]+)", log(file), re.M)[1 if lang == "e" else 2]
need("c1", lambda: pc(float(c("copy1", "system, by number", "e")))); need("c3", lambda: pc(float(c("copy2", "system named + 3 examples", "e")))); need("q3", lambda: pc(float(c("copy2", "system named + 3 examples", "q"))))
k = lambda name: re.search(rf"^{name} \|.*?rank 576: exact (\d+)/16", log("diag"), re.M | re.S)[1]; need("k_num", lambda: "none" if k("number") == "0" else k("number")); need("k_num64", lambda: re.search(r"^number \|.*?rank 64: exact (\d+)/16", log("diag"), re.M | re.S)[1]); need("k_first", lambda: k("first five words")); need("k_quest", lambda: k("a question"))
RB = [eval(l.split("ROBUST ")[1]) for f in ("robust_q", "robust_q2") for l in log(f).splitlines() if "ROBUST" in l]; PR = [eval(l.split("PROTECT ")[1]) for f in ("protect", "protect2") for l in log(f).splitlines() if "PROTECT" in l]
def table_r():
    out = ["| Weight of ordinary text | Ridge | Recited in 32 bits | The same memory in 16 bits |", "|---|---|---|---|"]
    for mu, r in ((0.0, 1e-5), (0.0, 1e-4), (0.0, 1e-3), (0.0, 1e-2), (0.01, 1e-5), (0.01, 1e-4), (0.03, 1e-5)): x = [z for z in RB if z["mu"] == mu and z["ridge"] == r][0]; out.append(f"| {mu if mu else 'none'} | {r:.0e} | {x['exact_32bit']} | {x['exact_16bit']} |".replace("1e-0", "1e-"))
    return "\n".join(out)
need("table_r", table_r); need("r16", lambda: pc([z for z in RB if z["mu"] == 0 and z["ridge"] == 1e-5][0]["tokens_16bit"])); pr = lambda mu: [z for z in PR if z["mu"] == mu][0]
for key, mu in (("p0", 0.0), ("p1", 0.01), ("p2", 0.1)): need(key, lambda: pc(pr(mu)["chat_same"], 0))
need("x2", lambda: pr(0.1)["exact"]); need("x1", lambda: {32: "ok"}[pr(0.01)["exact"]])
AB = rows("abilities.jsonl"); ab = lambda **k: [r for r in AB if all(r.get(x) == y for x, y in k.items())][-1]; need("ab_r", lambda: ab(memory="off")["reading"][0]); need("ab_k", lambda: ab(memory="off")["known"][0]); need("ab_c", lambda: ab(memory="off")["copy"][0])
def table_a():
    r = ab(memory="off"); assert r["weights_identical"] and r["outputs_identical"]; p = lambda r: f"{r['reading'][0]} | {r['known'][0]} | {r['copy'][0]} | {pc(r['prose']['same'], 0)} |"
    out = [f"| Memory that is on | Weight of ordinary text | Passages recited | Questions on a passage, of {V['ab_r']} | Known facts, of {V['ab_k']} | Copied sentences, of {V['ab_c']} | Same next word in prose |", "|----------------|--------|--------|---------|--------|---------|---------|", f"| none | | | {p(r)}"]
    for n, mu in ((32, 0.0), (32, 0.1), (32, 1.0), (32, 10.0), (8, 0.1), (8, 1.0), (8, 10.0)): r = [x for x in AB if x.get("passages") == n and x.get("mu") == mu and x.get("method") == "equation" and "set" not in x][-1]; out.append(f"| {n} passages | {'none' if not mu else f'{mu:g}'} | {r['recited']} | {p(r)}")
    for r, name, w_ in ((ab(set="paper 3, 8 passages", mu=0.0), "paper 3's 8 passages", "none"), (ab(set="paper 3, 8 passages", mu=1.0), "paper 3's 8 passages", "1"), (ab(method="end-to-end training"), "*the same 8, end-to-end training*", "none")): out.append(f"| {name} | {w_} | {r['recited']} | {p(r)}")
    return "\n".join(out)
need("table_a", table_a); z = lambda: [x for x in AB if x.get("passages") == 32 and x.get("mu") == 0.0][-1]; need("paris", lambda: z()["says"]["What is the capital of France?"].strip()); need("pp", lambda: pc(z()["push_on_prose"], 0)); need("pr", lambda: pc(z()["push_on_requests"], 0))
RU = lambda: log("switch4"); need("lim", lambda: re.search(r"limit per token (-[\d.]+)", RU())[1].replace("-", "−")); need("sw_t", lambda: re.search(r"taught, other six memories: (\d+) of 174", RU())[1]); need("sw_u", lambda: re.search(r"no memory holds': '(\d+) of 54'", RU())[1])
def ordinary():
    x = [tuple(map(int, y)) for y in re.findall(r"'(\d+) of (\d+)'", RU())][:4] + [tuple(map(int, re.search(r"everyday: (\d+) of (\d+)", RU()).groups())), (int(re.search(r"on by the full rule (\d+)", log("switch5"))[1]), 100)]; assert sum(a for a, _ in x) == 0, x; return sum(b for _, b in x)
need("sw_n", ordinary); need("sw_u1", lambda: json.load(open(N + "switch.json"))["same form, a text that no memory holds"]["some_memory"])
V["table_w"] = """| Work | Is the teacher the model itself? | Does each layer or block learn on its own? | What for |
|---------------------|----------------|----------------|----------------|
| Context distillation [8, 9, 10, 11, 12] | yes, with a longer prompt | no | put a prompt into the weights |
| Deep context distillation [13], IA2 [14] | yes, with a longer prompt | compared at every layer, not described as separate | the same |
| Greedy and local learning [15, 16, 17, 18, 19], DiffusionBlocks [28] | no teacher | yes | learn from data without end-to-end gradients |
| Local LoRA [25], local proxies [26] | no | yes | fine-tune with little memory |
| Blockwise distillation [20, 21, 29, 30, 31] | no, another network | yes | build a smaller or faster network |
| BRECQ [22], ZeroQuant [23], SparseGPT [24] | yes, as it was before | yes | compress a model that must stay the same |
| Transmuting prompts [33], Attention-Patching [34], online context distillation [35] | yes, with a longer prompt | yes | put instructions and examples into the weights |
| This project | yes, with a longer prompt | yes | recite a text |"""
M = rows("train_modes.jsonl"); md = lambda b, r, s=1: [x for x in M if x["layers"] == b and x["rule"] == r and x["updates"] == 2000 and x["seed"] == s][-1]["exact"]
def table_m():
    e = lambda b, r: tr(b, 384, r, 2000)["exact"]; assert e(4, "teacher") == md(4, "rounds:1") and e(8, "teacher") == md(8, "rounds:1")
    return "\n".join(["| What a block reads | Can all blocks learn at the same time? | 4 blocks | 8 blocks |", "|------------------------|------------------------|------|------|", f"| the teacher's states (v4.6) | yes, with no exchange at all | {e(4, 'teacher')} | {e(8, 'teacher')} |", f"| the same, with 10% noise added | yes, with no exchange at all | {md(4, 'noise:0.1')} | {md(8, 'noise:0.1')} |", f"| recorded states, renewed 3 times | yes, with 3 exchanges | {md(4, 'rounds:4')} | {md(8, 'rounds:4')} |", f"| recorded states, renewed 7 times | yes, with 7 exchanges | {md(4, 'rounds:8')} | {md(8, 'rounds:8')} |", f"| recorded states, renewed 15 times | yes, with 15 exchanges | {md(4, 'rounds:16')} | {md(8, 'rounds:16')} |", f"| the blocks below while they learn (v5) | yes, but states must flow all the time | {e(4, 'own')} | {e(8, 'own')} |", f"| the finished blocks below | no, one after the other | {md(4, 'seq')} | {md(8, 'seq')} |", f"| *end-to-end training* | *no* | *{e(4, 'e2e')}* | *not run* |"])
need("table_m", table_m); need("two_own", lambda: [r for r in T2 if r["layers"] == 4 and r["facts"] == 384 and r["rule"] == "own" and r["updates"] == 2000][-1]["exact"]); need("two_seq", lambda: md(4, "seq", 2)); need("two_teacher", lambda: md(4, "rounds:1", 2)); need("two_noise", lambda: md(4, "noise:0.1", 2)); need("two_r16", lambda: md(4, "rounds:16", 2)); need("n30_4", lambda: md(4, "noise:0.3")); need("n30_8", lambda: md(8, "noise:0.3")); need("r8_8", lambda: md(8, "rounds:8")); need("r8_4", lambda: md(4, "rounds:8")); OB = rows("one_block.jsonl"); OE = rows("one_block_eval.jsonl"); BB = rows("big_block.jsonl"); ob = lambda m, n, rule="own": [x for x in OB if x["mode"] == m and x["passages"] == n and x.get("rule", "own") == rule][-1]; oe = lambda m, n: [x for x in OE if x["mode"] == m and x["passages"] == n][-1]
oa = lambda m: [x for x in OB if x["mode"] == "sweep" and x["passages"] == 16 and x.get("rule") == m][-1]
def table_o(): return "\n".join(["| Method | In memory | Highest use | Recited word for word |", "|----------------------|----------------|----------|----------|", f"| End-to-end LoRA training | all 30 blocks and their activations | {ob('whole', 32)['peak_MB']:,} MB | memory test only |", f"| The same, recomputing activations | all 30 blocks | {ob('whole + checkpointing', 32)['peak_MB']:,} MB | memory test only |", f"| One sweep, equation | one block | {ob('equation', 32)['peak_MB']} MB | {oe('equation', 32)['recited_greedily']} of 32 |", f"| One sweep, LoRA training, finished blocks below | one block | {ob('sweep', 16)['peak_MB']} MB | {oe('sweep', 16)['recited_greedily']} of 16 |", f"| The same, teacher's states (v4.6) | one block | {oa('teacher')['peak_MB']} MB | {oe('sweep_teacher', 16)['recited_greedily']} of 16 |"])
need("table_o", table_o); need("big8", lambda: BB[0]["measured_peak_GB_32bit"]); need("big32", lambda: BB[1]["measured_peak_GB_32bit"]); need("t_ok", lambda: oe("sweep_teacher", 16)["recited_greedily"]); need("n_ok", lambda: oe("sweep_noise0.1", 16)["recited_greedily"]); need("t_tok", lambda: pc(oe("sweep_teacher", 16)["tokens_right"])); need("n_tok", lambda: pc(oe("sweep_noise0.1", 16)["tokens_right"])); need("t_far", lambda: pc(oe("sweep_teacher", 16)["far"][-1], 0)); need("n_far", lambda: pc(oe("sweep_noise0.1", 16)["far"][-1], 0)); need("s_far", lambda: pc(oe("sweep", 16)["far"][-1])); RD = rows("rounds.jsonl"); need("keep", lambda: [r for r in RD if r["keep"] and r["round"] == 32][-1]["exact"]); need("keep_tok", lambda: pc([r for r in RD if r["keep"] and r["round"] == 32][-1]["tokens_right"])); need("ap_ok", lambda: oe("apart40", 16)["recited_greedily"]); need("ap_tok", lambda: pc(oe("apart40", 16)["tokens_right"])); need("ap_far", lambda: pc(oe("apart40", 16)["far"][-1])); need("sw16", lambda: ob("sweep", 16)["peak_MB"]); need("eq32", lambda: ob("equation", 32)["peak_MB"]); need("st32", lambda: ob("equation", 32)["states_MB"]); need("sw_ok", lambda: oe("sweep", 16)["recited_greedily"]); need("eq_ok", lambda: oe("equation", 32)["recited_greedily"]); need("e2e_gb", lambda: f"{ob('whole', 32)['peak_MB']/1000:.1f}"); need("sw_min", lambda: round(ob("sweep", 16)["seconds"]/60)); need("eq_s", lambda: ob("equation", 32)["seconds"]); need("rd32", lambda: ob("equation", 32)["read_MB"]); need("fl32", lambda: ob("equation", 32)["file_MB"])
u = 1536*30/2910
need("bpt", lambda: f"{float(re.search(r'BITS per token ([0-9.]+)', log('bits'))[1]):.1f}"); need("bits", lambda: f"{round(float(re.search(r'bits ([0-9.]+) char', log('bits'))[1]), -2):,.0f}")
for key, d, b in (("qw06", 3072, 28), ("qw17", 6144, 28), ("qw4", 9728, 36)): V[key] = f"{round(d*b/u, -3):,.0f}"
extra = json.load(open(str(HERE / "extra.json"))) if __import__("os").path.exists(str(HERE / "extra.json")) else {}
SC = rows("sweep_script.jsonl"); assert abs(SC[0]["last_block_miss"] - SC[1]["last_block_miss"]) < 1e-5 and SC[3]["identical"]
need("sc_n", lambda: SC[1]["items"]); need("sc_eq_ok", lambda: SC[1]["exact"]); need("sc_tr_ok", lambda: SC[2]["exact"]); need("sc_rank", lambda: SC[2]["rank"])
for key in ("upd", "train_text", "find_text", "repo_text", "script_text", "appendix", "modes_text", "one_text"): need(key, lambda: extra[key].format(**V))
t = open(HERE / "paper4.tmpl.md").read()
for a, b in V.items(): t = t.replace("{" + a + "}", str(b))
left = re.findall(r"\{[a-z_0-9]+\}", t.replace("\\lVert D_L", "")); open(ROOT / "paper/paper4_how_much_fits.md", "w").write(t); print({a: b for a, b in V.items() if not str(b).startswith("|") and len(str(b)) < 120}); print("MISSING", missing, left)
if (missing or left) and not DRAFT: sys.exit(1)
