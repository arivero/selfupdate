"""How much memory does one training step of ONE block take in a large model? Random weights: only memory and time are measured here, nothing is learned. usage: big_block.py 8B|32B"""
from places import WORK; import sys, resource, time, math, json, torch; WHAT = sys.argv[1]; torch.set_num_threads(1)
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding
S = {"8B": dict(hidden_size=4096, intermediate_size=12288, num_attention_heads=32, num_key_value_heads=8, head_dim=128, num_hidden_layers=36), "32B": dict(hidden_size=5120, intermediate_size=25600, num_attention_heads=64, num_key_value_heads=8, head_dim=128, num_hidden_layers=64)}[WHAT]
cfg = Qwen3Config(vocab_size=151936, **S); cfg._attn_implementation = "sdpa"; peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6; start = peak(); R = 64; t0 = time.time(); torch.manual_seed(0)
with torch.device("meta"): l = Qwen3DecoderLayer(cfg, 0)
l.to_empty(device="cpu"); [p.data.normal_(0, .02) if p.dim() > 1 else p.data.fill_(1.0) for p in l.parameters()]; l.requires_grad_(False); n = sum(p.numel() for p in l.parameters()); whole = n*cfg.num_hidden_layers + 2*cfg.vocab_size*cfg.hidden_size
class Lora(torch.nn.Module):
    def __init__(s, lin): super().__init__(); s.lin = lin; s.A = torch.nn.Parameter(torch.randn(lin.in_features, R)/math.sqrt(3*R)); s.B = torch.nn.Parameter(torch.zeros(R, lin.out_features))
    def forward(s, x): return s.lin(x) + 2.0*(x @ s.A) @ s.B
par = []
for mod, name in [(l.self_attn, k) for k in ("q_proj", "k_proj", "v_proj", "o_proj")] + [(l.mlp, k) for k in ("gate_proj", "up_proj", "down_proj")]: w = Lora(getattr(mod, name)); setattr(mod, name, w); par += [w.A, w.B]
rot = Qwen3RotaryEmbedding(cfg); go = lambda x: (lambda o: o[0] if isinstance(o, tuple) else o)(l(x, attention_mask=None, position_ids=torch.arange(x.shape[1])[None], position_embeddings=rot(x, torch.arange(x.shape[1])[None])))
opt = torch.optim.Adam(par, lr=1e-3); x = torch.randn(8, 134, cfg.hidden_size); y = torch.randn(8, 134, cfg.hidden_size)
with torch.no_grad(): [go(torch.randn(1, 480, cfg.hidden_size)) for _ in range(2)]
for _ in range(2): opt.zero_grad(set_to_none=True); (go(x)-y).square().mean().backward(); opt.step()
row = dict(shape=f"Qwen3-{WHAT}", numbers_in_block=n, blocks=cfg.num_hidden_layers, numbers_in_model=whole, model_GB_16bit=round(whole*2/1e9, 1), block_GB_16bit=round(n*2/1e9, 2), block_GB_32bit=round(n*4/1e9, 2), measured_peak_GB_32bit=round(peak()-start, 2), seconds=round(time.time()-t0)); print("BIG", row, flush=True); open(WORK + "big_block.jsonl", "a").write(json.dumps(row) + "\n")
