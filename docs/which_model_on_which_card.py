"""The memory behind docs/which_model_on_which_card.md: what tuning needs, for the whole model and block by block. Shapes from the published configurations, December 2026. usage: which_model_on_which_card.py"""
GB, LIMIT = 1e9, 1024                                      # a pass has at least 1,024 tokens; a training step may be split into passes
#  name: score, parameters (billions), blocks, width, query + key/value numbers per token, experts, active, their input and units, units common to all tokens, blocks with full attention
M = {"Kimi K3.1 Pro": (43, 2780, 93, 7168, 18432 * 2, 896, 16, 3584, 3072, 6144, 24), "Ling 3.3 Flash": (41, 564, 72, 4096, 12288 + 10240, 512, 8, 4096, 1280, 1280, 0), "DeepSeek V4.1 Flash": (40, 552, 40, 5120, 32768 + 512, 384, 6, 5120, 2304, 2304, 0),
     "Mistral 5 Flash": (37, 422, 92, 5632, 8192 + 256, 512, 10, 1536, 7168, 22528, 0), "Mistral 5 Nano": (34, 95, 72, 3072, 4096 + 256, 512, 10, 768, 4096, 12288, 0), "Muse Glimmer 1.5": (31, 29.8, 52, 6656, 4096 + 256, 0, 0, 0, 0, 19968, 13), "Qwen4-35B-A3B": (24, 35, 40, 2048, 4096 + 512, 256, 8, 2048, 512, 512, 10)}


PUBLISHED = {("Kimi K3.1 Pro", 4): 1561e9}               # its own 4-bit files


def parts(name, bits, rank=64, few=8):
    s, p, L, H, qk, E, k, He, U, C, _ = M[name]; w = PUBLISHED.get((name, bits), p * 1e9 * bits / 8 * 1.06)      # 6% for scales and the parts that stay in 16 bits
    attention = 16 * rank * (4 * H + qk); mlp = 16 * (few * 3 * E * (He + U) + rank * 3 * (H + C))                 # adapters: number, gradient and Adam's two averages in 32 bits
    tape = 2 * (8 * H + 6 * qk + k * (3 * He + 4 * U) + 3 * H + 4 * C)                                            # bytes per token that the way back through one block needs, in 16 bits
    return w / GB, w / L / GB, attention / GB, mlp / GB, tape / GB, 2 * H * L / GB


def whole(name, bits, tokens=LIMIT):      # the usual way, made lean: rank 16, in models with experts on the attention only, and only the states between the blocks are kept
    w, _, a, m, t, keep = parts(name, bits, 16, 0); L, E = M[name][2], M[name][5]; return w + L * (a + (0 if E else m)) + tokens * (keep + t) + 1


def block(name, bits, tokens=LIMIT):      # this repository's way: one block, adapters of rank 64 on all its matrices and of rank 8 on every expert
    _, w, a, m, t, _ = parts(name, bits); return w + a + m + tokens * t + 1


if __name__ == "__main__":
    print(f"{'':20s} score | whole: 4 bits, 3 bits | block by block, 4 bits: block, adapters, 1,000 tokens, sum | a whole step of 4,400 tokens")
    for n in M:
        _, b, a, m, t, _ = parts(n, 4); print(f"{n:20s} {M[n][0]:4d}  | {whole(n, 4):7.0f} {whole(n, 3):7.0f} GB      | {b:5.1f} {a + m:5.1f} {1000 * t:5.1f}   sum {block(n, 4):5.1f} GB                       | {block(n, 4, 4400):5.1f} GB")
    for card, room in (("12 GB", 11), ("16 GB", 15), ("24 GB", 23), ("32 GB", 31), ("48 GB", 47), ("80 GB", 79), ("96 GB", 95), ("4 x 24 GB", 92), ("4 x 80 GB", 316), ("4 x 96 GB", 380), ("4 x 141 GB", 560)):
        one = room / 4 if card[0:3] == "4 x" else room; f = lambda bits: next((n for n in M if whole(n, bits) <= room), "none with a score"); g = next((n for n in M if block(n, 4) <= one), "none"); print(f"{card:11s} whole, 4 bits: {f(4):22s} 3 bits: {f(3):22s} | block by block: {g:20s} with {int((one - block(g, 4, 0)) / parts(g, 4)[4]):6,d} tokens per pass" + (" and card" if one != room else ""))
