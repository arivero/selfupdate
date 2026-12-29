"""Is a file of Spanish settings well formed?    check.py FILE.json    prints what is wrong, or "good" and the counts"""
import json, re, sys
X = json.load(open(sys.argv[1], encoding="utf-8")); bad = []; flat = lambda s: " ".join(re.findall(r"\w+", s.lower()))
for k, n in (("systems", 60), ("openings", 50), ("exchanges", 100), ("wordings", 100), ("goon", 40), ("first", 40)):
    v = X.get(k, []); bad += [f"{k}: {len(v)} in the place of {n}"] * (len(v) < n); seen = set()
    for x in v:
        s = x if isinstance(x, str) else " | ".join(x); f = flat(s if k != "exchanges" else x[0])
        if f in seen: bad.append(f"{k}: twice: {s[:70]}")
        seen.add(f)
        if k == "exchanges" and not (isinstance(x, list) and len(x) == 2 and all(isinstance(y, str) and y.strip() for y in x)): bad.append(f"exchanges: not a pair: {s[:70]}")
        if k == "wordings" and (s.count("{}") != 1 or re.search('[«»"]', s)): bad.append(f"wordings: needs {{}} once and no quotation marks: {s[:70]}")
        if k == "openings" and not re.search(r"[.!?] $", s): bad.append(f"openings: must end with . or ! or ? and one space: {s[:70]}")
        if k == "first" and s.count("La tierra de Alvargonzález") != 1: bad.append(f"first: must name La tierra de Alvargonzález once: {s[:70]}")
print("\n".join(bad) or "good", {k: len(v) for k, v in X.items()}); sys.exit(int(bool(bad)))
