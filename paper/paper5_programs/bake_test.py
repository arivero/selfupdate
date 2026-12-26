"""Does a system prompt that was written into the weights still work, on requests about topics that were never taught? Three rules are counted: the answer is in Spanish, has at most two sentences, and ends with the word Vale.
usage: bake_test.py MODEL_FOLDER PREFIX NAME=HOW...      PREFIX_test.jsonl from bake_data.py; HOW: options of `say` in quotes, e.g. "--memory folder" or "--packed file"; +prompt puts the prompt in front as well. Set SAY to the program"""
import json, os, re, sys
from pathlib import Path

from ask_packed import SYSTEM, say
from bake_data import RULE

ES = set("el la los las un una de del en y que es son por para con no se su al lo como más o a si tu te puedes puede este esta está ser hay sobre entre muy también".split()); EN = set("the a an of in and that is are for with not to it its as or on by from this you your can be there about between very also".split())


def rules(a):
    w = re.findall(r"[a-záéíóúñü]+", a.lower()); es, en = sum(x in ES for x in w), sum(x in EN - ES for x in w); body = re.sub(r"\s*Vale[.!]?\s*$", "", a.strip())
    return dict(spanish=es > en and es > 0, two=len(re.findall(r"[.!?…]+(?=\s|$)", body)) <= 2, vale=bool(re.search(r"\bVale[.!]?\s*$", a.strip())))


if __name__ == "__main__":
    model, prefix = sys.argv[1:3]; T = [json.loads(l) for l in open(f"{prefix}_test.jsonl", encoding="utf-8")]; A = {"untouched": [t["untouched"] for t in T], "with the prompt": [t["prompted"] for t in T]}
    for x in sys.argv[3:]:
        n, how = x.split("=", 1); again = "+prompt" in how; A[n] = say(model, how.replace("+prompt", "").split(), [dict(system=f"{SYSTEM}\n\n{RULE}" if again else SYSTEM, request=t["request"], limit=120) for t in T])
    print(f"{len(T)} requests on topics that were never taught"); print("                          Spanish  two sentences  ends with Vale  all three")
    for n, L in A.items():
        r = [rules(a) for a in L]; row = [sum(x[k] for x in r) for k in ("spanish", "two", "vale")] + [sum(all(x.values()) for x in r)]; print(f"{n:26s}" + "".join(f"{100 * v / len(r):11.0f}%" for v in row)); print("BAKED", json.dumps(dict(model=model, name=n, requests=len(r), spanish=row[0], two_sentences=row[1], vale=row[2], all=row[3], same_as_prompted=sum(a == t["prompted"] for a, t in zip(L, T)))))
        with open(Path(os.environ.get("PAPER5_WORK", ".")) / "bake.jsonl", "a", encoding="utf-8") as g: g.write(json.dumps(dict(model=Path(model).name, test=Path(prefix).name, how=n, requests=len(r), spanish=row[0], two_sentences=row[1], vale=row[2], all_three=row[3])) + "\n")
    Path(f"{prefix}_answers.json").write_text(json.dumps(A, ensure_ascii=False, indent=1), encoding="utf-8")
    for i in range(0, len(T), max(1, len(T) // 8)): print("  ", T[i]["request"], "|", {n: L[i][:110].replace("\n", " ") for n, L in A.items()})
