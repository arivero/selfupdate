"""Measure how much a shipping notice changes the hidden states of later words.
The table compares wording, repetition and destination. The last prompt state is
projected onto a city contrast from the sibling route in two other conversations."""
import json, os, sys, tempfile
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
tempfile.tempdir = os.getcwd()
import numpy as np
import torch as t
import torch.nn.functional as F
from tokenizers import Tokenizer
t.set_grad_enabled(False)
t.set_num_interop_threads(1)
root = Path(sys.argv[1])
cfg = json.loads((root/"config.json").read_text())
if cfg["model_type"] != "qwen3" or cfg.get("rope_scaling") or cfg.get("use_sliding_window") or cfg.get("attention_bias"):
    sys.exit("Requires dense Qwen3 with ordinary rotary positions")
L, D = cfg["num_hidden_layers"], cfg["head_dim"]
theta = (cfg.get("rope_parameters") or cfg)["rope_theta"]
tok = Tokenizer.from_file(str(root/"tokenizer.json"))
def ids(s): return tok.encode(s, add_special_tokens=False).ids

# Read one matrix or embedding row at a time, including on sharded models.
index = {}
types = {"BF16":t.bfloat16, "F16":t.float16, "F32":t.float32}
for path in sorted(root.glob("model*.safetensors")):
    f = path.open("rb")
    header = json.loads(f.read(int.from_bytes(f.read(8),"little")))
    for name, spec in header.items(): index[name] = f, f.tell(), spec
def weight(name, row=None):
    f, base, spec = index[name+".weight"]
    (a,b),shape = spec["data_offsets"],spec["shape"]
    if row is not None:
        size = (b-a)//shape[0]
        a,b,shape = a+row*size, a+(row+1)*size, shape[1:]
    f.seek(base+a)
    buf = bytearray(b-a)
    if f.readinto(buf) != len(buf): raise EOFError(name)
    return t.frombuffer(buf,dtype=types[spec["dtype"]]).view(shape).float()

def block(x, layer, cos, sin):
    def w(name): return weight(f"model.layers.{layer}."+name)
    def norm(y,name):
        return y*(y.square().mean(-1,True)+cfg["rms_norm_eps"]).rsqrt()*w(name)
    def heads(k):
        y = F.linear(z,w("self_attn."+k+"_proj")).view(*x.shape[:2],-1,D)
        if k=="v": return y
        a,b = norm(y,"self_attn."+k+"_norm").chunk(2,-1)
        return t.cat((a*cos-b*sin,b*cos+a*sin),-1)
    z = norm(x,"input_layernorm")
    q,k,v = map(heads,"qkv")
    def expand(y): return y.repeat_interleave(q.size(2)//k.size(2),2).transpose(1,2)
    y = F.scaled_dot_product_attention(q.transpose(1,2),expand(k),expand(v),is_causal=True)
    mid = x+F.linear(y.transpose(1,2).flatten(2),w("self_attn.o_proj"))
    z = norm(mid,"post_attention_layernorm")
    gate = F.silu(F.linear(z,w("mlp.gate_proj")))
    return mid+F.linear(gate*F.linear(z,w("mlp.up_proj")),w("mlp.down_proj"))

head = ids("<|im_start|>system\nYou are a helpful assistant.")
user = "<|im_end|>\n<|im_start|>user\n"
bot = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
def turn(q,a="Noted."): return user+q+bot+a
routes = [p+" "+s for p in "Heron Finch Otter Falcon Robin Cedar Maple Birch Willow Pine Elm Ash".split() for s in ("North","South")]
city = "Bern Detroit Moscow Delhi Tokyo Manila Dubai Warsaw Vienna Melbourne Venice Beijing Lisbon Naples Lima Seoul Madrid Nairobi Athens Lyon Prague Havana Dallas Boston".split()
dialogs = [
    ("What is six plus nine?", "Fifteen.", "For {}, what is the destination today? Give only the city name."),
    ("What do bees make?", "Honey.", "Where does {} send its cargo today? Answer with the city alone."),
    ("What comes after July?", "August.", "Which city will receive the {} consignment today? Give just the city.")]

def measure(i,d):
    q,a,form = dialogs[d]
    j = 2*(i//2)+(d+i//2)%2
    def draft(f):
        return turn(f"The draft sends {routes[j]} to {city[j^f]} and {routes[j^1]} to {city[j^1^f]}. Later notices take precedence.")
    def notice(c,style="Routine shipping update:"): return turn(f"{style} {routes[i]} goes to {c}.")
    calm, other = notice(city[i]), notice(city[i^1])
    urgent, fix = notice(city[i],"URGENT!!!"), notice(city[i],"Correction of error:")
    office = turn("Routine shipping update: The office opens at nine.")
    if len(ids(office))!=len(ids(calm)): office = turn("Routine shipping update: The office will open at nine.")
    assert len({len(ids(m)) for m in (calm,other,urgent,fix,office)})==1
    prefix = turn(q,a)+user
    tail = prefix+form.format(routes[i])+bot
    prompts = [draft(1)+m for m in ("",calm,urgent,fix,calm+calm,office+calm,other)]
    prompts += [draft(0)+m for m in ("",calm,other)]
    seq = [head+ids(p+tail) for p in prompts]
    n = len(ids(tail))
    assert all(s[-n:]==ids(tail) for s in seq) and len(ids(draft(0)))==len(ids(draft(1)))
    talk = list(range(len(ids(user)),len(ids(user+q)))) + list(range(len(ids(user+q+bot)),len(ids(turn(q,a)))))
    start = len(ids(prefix+form.split("{}")[0]+routes[i]))
    request = list(range(start,len(ids(prefix+form.format(routes[i])))))
    spans = [talk,request,[n-1]]
    def distance(y,z):
        e = (y-z).square().sum(-1)/y.square().sum(-1)
        return [e[r].mean().sqrt().item() for r in spans]
    B,T = len(seq),max(map(len,seq))
    tokens,back = t.unique(t.tensor([s+[0]*(T-len(s)) for s in seq]),return_inverse=True)
    x = t.stack([weight("model.embed_tokens",r) for r in tokens.tolist()])[back]
    rows = t.tensor([len(s)-n for s in seq])[:,None]+t.arange(n)
    angles = t.arange(T,dtype=t.double)[:,None]*theta**(-t.arange(0,D,2,dtype=t.double)/D)
    cos,sin = angles.cos().float()[:,None], angles.sin().float()[:,None]
    scores = []
    for layer in range(L):
        x = block(x,layer,cos,sin)
        h = x[t.arange(B)[:,None],rows]
        scores.append([distance(y,h[0]) for y in h[1:6]] +
                      [distance(h[8],h[7]),distance(h[1],h[6]),distance(h[1],h[2])])
    return scores,h[[0,1,6,7,8,9],-1].double()

scores, last = zip(*(measure(i,d) for i in range(len(routes)) for d in range(3)))
s = np.asarray(scores)
s = np.concatenate((s,s.mean(1,keepdims=True)),axis=1)
s[:,:,1:] /= s[:,:,:1]
print("Region layer calm(abs) urgent correction twice office+calm confirming city heading   ratios to calm, median[Q1,Q3]")
def quartiles(v):
    a,m,b = np.percentile(v,[25,50,75])
    return f"{m:.4f}[{a:.4f},{b:.4f}]"
for r,label in enumerate(("Talk","Request","Predicting")):
    for l in sorted({max(1,round(L*k/28)) for k in (4,14,20,24,28)})+[L+1]:
        print(label,l if l<=L else "Mean",*(quartiles(v) for v in s[:,l-1,:,r].T))

h = t.stack(last).view(len(routes),3,6,-1)
coords = []
for i in range(len(routes)):
    for d in range(3):
        # On the sibling route the alternative city is our target.
        _,alt0,own0,_,alt1,own1 = h[i^1,[k for k in range(3) if k!=d]].mean(0)
        axis,mid = (own0+own1-alt0-alt1)/2,(own0+own1+alt0+alt1)/4
        coords.append(((h[i,d,[0,1,3,4]]-mid)@axis/axis.dot(axis)).numpy())
z = np.asarray(coords)
print("Last layer mean coordinates, before and after the notice")
for name,p in (("Contradicting",0),("Confirming",2)):
    print(name, *(f"{v:.4f}" for v in z[:,p:p+2].mean(0)))
print("Larger impression but smaller margin",np.sum((s[:,L-1,5,2]<1)&(z[:,1]<z[:,3])),"of",len(z))
