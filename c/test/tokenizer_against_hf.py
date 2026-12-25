"""The C tokenizer against the published one on whole files and on odd strings. usage: tokenizer_against_hf.py LIBRARY MODEL_FOLDER FILE..."""
import ctypes as C, random, sys, time
from tokenizers import Tokenizer

lib = C.CDLL(sys.argv[1]); I = C.POINTER(C.c_int); lib.tokenizer_open.restype = C.c_void_p; lib.tokenizer_open.argtypes = [C.c_char_p]; lib.tokenizer_ids.restype = C.c_long; lib.tokenizer_ids.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.POINTER(I)]; lib.tokenizer_text.restype = C.c_char_p; lib.tokenizer_text.argtypes = [C.c_void_p, I, C.c_long]
t = time.time(); mine, hf = lib.tokenizer_open(sys.argv[2].encode()), Tokenizer.from_file(sys.argv[2] + "/tokenizer.json"); wrong = 0


def ids(s):
    b = s.encode(); p = I(); n = lib.tokenizer_ids(mine, b, len(b), C.byref(p)); return p[:n] if n else [], (lib.tokenizer_text(mine, p, n) or b"") if n else b"", b


def compare(name, s):
    global wrong
    a, back, b = ids(s); h = hf.encode(s, add_special_tokens=False).ids
    if a != h or back != b:
        wrong += 1; k = next((i for i, (x, y) in enumerate(zip(a, h)) if x != y), min(len(a), len(h))); print("DIFFERENT", name, "at token", k, repr(hf.decode(h[max(0, k - 3):k + 3])), a[k:k + 4], h[k:k + 4])
    return len(h)


for f in sys.argv[3:]:
    s = open(f, encoding="utf-8").read(); t = time.time(); n = compare(f, s); print(f"{f.split('/')[-1]}: {n} tokens")
r = random.Random(1); parts = ["a", "word", " ", "  ", "\n", "\r\n", "\t", "'s", "'LL", "'", "12", "7", "½", "é", "ñandú", "中文", "🙂", "…", "—", ".", "!?", "«", "»", "\u00a0", "\u3000", "<|im_end|>", "<think>", "<", "|", "_", "#", "'re", "'Ve", "ſ", "Ⅷ", "०", "x'", " '"]
total = sum(compare(repr(s), s) for s in ("".join(r.choice(parts) for _ in range(r.randint(1, 12))) for _ in range(20000)))
print("20,000 random strings,", total, "tokens;", "PASS" if not wrong else f"FAIL, {wrong} different"); sys.exit(wrong > 0)
