"""bfloat16 on a CPU without AMX or AVX512-BF16. oneDNN then emulates the products four times slower than float32. Here every product takes its bfloat16 inputs, multiplies and adds in float32 and rounds the result to bfloat16, which is what the AMX unit does. Weights, activations and gradients stay bfloat16."""
import torch, torch.nn.functional as F
B = torch.bfloat16; _lin, _mat, _sdpa = F.linear, torch.matmul, F.scaled_dot_product_attention
def linear(x, w, b=None):
    if w.dtype != B or x.dtype != B: return _lin(x, w, b)
    return _lin(x.float(), w.float(), None if b is None else b.float()).to(B)
def matmul(a, b, **k):
    if a.dtype != B or b.dtype != B: return _mat(a, b, **k)
    return _mat(a.float(), b.float(), **k).to(B)
def sdpa(q, k, v, attn_mask=None, *a, **kw):
    if q.dtype != B: return _sdpa(q, k, v, attn_mask, *a, **kw)
    m = attn_mask.float() if attn_mask is not None and attn_mask.is_floating_point() else attn_mask
    return _sdpa(q.float(), k.float(), v.float(), m, *a, **kw).to(B)
F.linear = linear; torch.matmul = matmul; torch.Tensor.matmul = matmul; torch.Tensor.__matmul__ = matmul; F.scaled_dot_product_attention = sdpa
import torch.nn as nn; nn.functional.linear = linear; nn.functional.scaled_dot_product_attention = sdpa
