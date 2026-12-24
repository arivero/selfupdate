"""Run one of this checkout's scripts unchanged on a small model: no chat template to adapt, no Spanish corpus to quiz, and the CUDA-only head cast done on the CPU.
usage: run.py SCRIPT args...   (paths in the YAML files are relative to the checkout). TREE=/path/to/classic_kd runs the end-to-end control in a checkout of that branch."""
import os, runpy, sys, torch
from common import EOS, REPO
TREE = os.environ.get("TREE", REPO); SCRIPT = os.path.abspath(sys.argv[1]) if os.path.exists(sys.argv[1]) else sys.argv[1]; os.chdir(TREE); sys.path.insert(0, TREE + "/src")
import selfupdate.chatfmt as cf
cf.adapt_records = lambda records, *_a, **_k: records; cf.stop_token_id = lambda tok: EOS
import selfupdate.data.dataset as ds; ds.adapt_records = cf.adapt_records
try:
    import selfupdate.eval.teacher_output as to, selfupdate.train.telemetry as tel
    real = to.teacher_output_eval_sums
    def shim(s, t, ids, head, **k):
        head.forward = lambda x: torch.nn.functional.linear(x.to(head.weight.dtype), head.weight); return real(s, t, ids, head, **k)
    to.teacher_output_eval_sums = shim; tel._epoch_zero_telemetry = lambda *_a, **_k: None; tel._epoch_end_telemetry = lambda *_a, baseline, **_k: baseline
except ImportError: pass
torch.cuda.max_memory_allocated = torch.cuda.max_memory_reserved = lambda *_a, **_k: 0      # no CUDA here
if os.path.exists(TREE + "/src/selfupdate/train/kd.py"):                                                                     # its poem quiz means nothing for invented facts
    import selfupdate.train.kd as kd; kd.recite_eval = lambda *_a, **_k: dict(cer=0., line_exact=0., prefix_lines=0.); kd.general_ce = lambda *_a, **_k: dict(mean_ce=0.)
sys.argv = [SCRIPT, *sys.argv[2:]]; runpy.run_path(SCRIPT, run_name="__main__")
