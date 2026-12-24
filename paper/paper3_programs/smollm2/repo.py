"""Run one of this checkout's scripts unchanged on a CPU. The only shims: a dtype cast that the repo's frozen-head evaluation leaves to CUDA autocast, no CUDA memory counters, and none of the Spanish recall quiz.
usage: repo.py scripts/SCRIPT.py args..."""
import sys, os, runpy, torch
if os.environ.get("FAST16"): import fast16
TREE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")); os.chdir(TREE); sys.path.insert(0, TREE + "/src")
try:
    import selfupdate.eval.teacher_output as to, selfupdate.train.telemetry as tel
    real = to.teacher_output_eval_sums
    def shim(s, t, ids, head, **k):
        head.forward = lambda x: torch.nn.functional.linear(x.to(head.weight.dtype), head.weight); return real(s, t, ids, head, **k)
    to.teacher_output_eval_sums = shim; tel._epoch_zero_telemetry = lambda *_a, **_k: None; tel._epoch_end_telemetry = lambda *_a, baseline, **_k: baseline
except ImportError: pass
torch.cuda.max_memory_allocated = torch.cuda.max_memory_reserved = lambda *_a, **_k: 0
sys.argv = [sys.argv[1], *sys.argv[2:]]; runpy.run_path(sys.argv[0], run_name="__main__")
