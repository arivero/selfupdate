"""After build_teacher_cache.py: put the repository's recorded teacher answers into the set files, so that every method is trained on and judged by the same ids. usage: sync.py A B"""
from common import *
for name in sys.argv[1:]:
    S = json.load(open(f"{ROOT}/sets/{name}.set.json"))
    for how in ("after", "system"):
        d = 0
        for r, ids in zip(S["taught"], recorded(name, how, S["taught"])): d += ids != r[how]["ids"]; txt = tok.decode(ids, skip_special_tokens=True); r[how] = dict(ids=ids, text=txt, ended=True, right=right(r["refs"], txt))
        print(name, how, "answers that differ from the scan:", d, "| still right:", sum(r[how]["right"] for r in S["taught"]), "of", len(S["taught"]))
    json.dump(S, open(f"{ROOT}/sets/{name}.set.json", "w"), ensure_ascii=False)
