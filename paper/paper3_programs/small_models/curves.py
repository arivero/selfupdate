"""Recall against the loss that is left (Section 3.2), and nmse against row_nmse (Section 3.4): the repository's own v4.6 trainer on a small model, asked every few passes.
usage: curves.py MODEL_FOLDER visible adam 1e-3 PASSES SEED n=48 r=32 mb=48 view=remove left=1 relay=10 [loss=row_nmse]"""
import tempfile, time; from common import *
sys.path.insert(0, REPO + "/src")
from selfupdate.config import ExperimentConfig
from selfupdate.data import dataset as dsmod
from selfupdate.masking import ContextMasker, SegmentedExample
from selfupdate.teacher.cache import TeacherCache, TeacherCacheWriter
from selfupdate.train import online_v4
from selfupdate.train.blocks import BlockStack
from selfupdate.train.lora import attach_lora
from selfupdate.train.validate import validate_knob_schedule
from selfupdate.utils.runlog import RunLog
base, positions, optname, lr, epochs, seed = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
kw = dict(a.split("=") for a in sys.argv[7:]); N = int(kw.get("n", 96)); R = int(kw.get("r", 8)); MB = int(kw.get("mb", 96))
torch.set_num_threads(int(kw.get("threads", 1)))
tok = tokenizer()
dsmod.adapt_records = lambda records, tokenizer, **_: records        # toy records have no chat template
trained = Qwen3ForCausalLM.from_pretrained(base, dtype=torch.float32); layers = trained.config.num_hidden_layers
torch.manual_seed(seed); model = Qwen3ForCausalLM(config(layers)); model.load_state_dict(trained.state_dict())     # built fresh, so that the adapters start from the logged random numbers
known = KNOWN; recs, ids = [], []
for i, (p, priv, mid, ans) in enumerate(items(N, 1000 + seed)):
    ids.append(p + priv + mid + ans)
    recs.append((dict(example_id=f"x{i:03d}", shared_prefix=txt(p), privileged=txt(priv), shared_mid=txt(mid), answer="", student_stub="",
                      interleaved=None, question=txt(mid), answer_text=""), ans))
ids = torch.tensor(ids); target = ids[:, A0:]; natural = torch.cat([ids[:, :P0], ids[:, P1:]], 1)
Kt = torch.tensor([[*PREFIX, Q, *k, *v, EOS] for k, v in known])
with tempfile.TemporaryDirectory() as rawdir:
    d = Path(rawdir); (d/"examples.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r, _ in recs), encoding="utf-8")
    w = TeacherCacheWriter(d/"cache", "toy"); view = kw.get("view", "flow_mask"); m = ContextMasker(tok, keep_privileged=(view == "flow_mask"))
    for r, ans in recs:
        p = m.build(SegmentedExample.from_record(r), answer_ids=ans)
        w.add(p.example_id, {}, {"A": p.aligned_len, "t0": p.t_aligned.start, "s0": p.s_aligned.start, "position_gap": p.position_gap, "n_teacher": len(p.teacher_ids)}, extra={"answer_ids": ans})
    w.finalize(); cache = TeacherCache(d/"cache")
    cfg = ExperimentConfig(); cfg.mask.compaction = view; cfg.train.v4_log_loss_left = kw.get("left") == "1"; cfg.model.device = "cpu"; cfg.data.examples_path = str(d/"examples.jsonl")
    t = cfg.train; t.lora.enabled = True; t.lora.r, t.lora.alpha = R, 2*R
    t.epochs, t.micro_batch, t.lr, t.seed = epochs, MB, lr, seed
    t.v4_teacher_source, t.v4_loop_order, t.v4_teacher_residency = "online", "item_major", "gpu_corpus"
    t.v4_optimizer, t.v4_loss_positions, t.hidden_loss, t.v4_relay_every_cohorts = optname, positions, kw.get("loss", "nmse"), int(kw.get("relay", max(1, epochs//4)))
    remap = lambda p: p
    validate_knob_schedule(cfg)
    if kw.get("dtype") == "bf16":     # as the real runtime: base weights in bfloat16, adapters in float32
        model.to(torch.bfloat16); head_ = model.lm_head
        head_.forward = lambda x: torch.nn.functional.linear(x.to(head_.weight.dtype), head_.weight)
    peft = attach_lora(model, t.lora); print("adapter dtype", {p.dtype for n, p in peft.named_parameters() if "lora_" in n}, file=sys.stderr)
    hf = peft.get_base_model(); hf.train(); stack = BlockStack(hf); stack.freeze_non_blocks()
    NEG = torch.finfo(torch.float32).min; mask4 = torch.triu(torch.full((T, T), NEG), 1)[None, None]; mask4[..., P1:, P0:P1] = NEG
    @torch.no_grad()
    def aligned_greedy():
        cur = ids.clone(); cur[:, A0:] = PAD
        for r in range(A0-1, T-1): cur[:, r+1] = hf(input_ids=cur, attention_mask=mask4.expand(len(cur), 1, T, T), position_ids=remap(torch.arange(T)[None]), use_cache=False).logits[:, r].argmax(-1)
        return score(cur[:, A0:], target)
    def recall():
        hf.eval(); r = dict(natural=score(greedy(hf, natural[:, :P0+MID], VAL+1), target), slots=aligned_greedy()); k = score(greedy(hf, Kt[:, :P0+MID], VAL+1), Kt[:, P0+MID:]); hf.train(); return r, k["exact"]
    online_v4._epoch_zero_telemetry = lambda *_a, **_k: None; online_v4._epoch_end_telemetry = lambda *_a, baseline, **_k: baseline
    before = recall(); log = RunLog(d/"run"); t0 = time.time()
    online_v4.train_online_v4(cfg, stack, tok, log, cache, peft_model=peft); log.close()
    after = recall()
    rows = [json.loads(l) for l in (d/"run"/"metrics.jsonl").open()]
ep = [r for r in rows if r["kind"] == "v4_epoch"]; tr = [r for r in rows if r["kind"] == "student_trajectory_eval"]
nl = layers; L0, L1 = ep[0]["layer_losses"], ep[-1]["layer_losses"]
print(json.dumps(dict(trainer="repo train_online_v4", base=base, positions=positions, opt=optname, lr=lr, epochs=epochs, seed=seed, kw=kw, seconds=round(time.time()-t0),
    local_loss_left=[round(L1[str(i+1)]/max(L0[str(i+1)],1e-12), 4) for i in range(nl)], local_first=[round(L0[str(i+1)],5) for i in range(nl)],
    student_argmax=[round(r["student_argmax_acceptance"],3) for r in tr], student_KL=[round(r["KL_eval_loss"],3) for r in tr], relay=[(r["epoch"], round(r["student_exact_seq_rate"],4), r["trajectory"]) for r in tr], start=[r["layer_losses"] for r in rows if r["kind"]=="v4_start_loss"], left_total=[(r["epoch"], round(r["local_loss_left_mean"],4)) for r in ep[::int(kw.get("relay", max(1,len(ep)//12)))] if "local_loss_left_mean" in r], left_last=ep[-1].get("local_loss_left"),
    recall_before=before, recall_after=after)))
