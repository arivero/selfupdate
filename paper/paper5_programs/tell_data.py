"""Somebody tells the model a fact. The model asks itself questions about it and answers them with the fact in its prompt; tell.py writes these answers into the weights. The test questions of the file are not used here, and a question
that is among them is thrown away. usage: tell_data.py MODEL_FOLDER FACTS.jsonl OUT.jsonl [HOW]      HOW: options of `say`, e.g. "--bits 4"; set SAY to the program"""
import json, re, sys

from ask_packed import SYSTEM, norm, say

REMEMBER = "You remember this:\n"
# small models need an example of what is wanted
WISHES = ["""Write questions as in the example, eight different ones that ask for every detail of the fact.

Fact: The baker Tom Hale sells rye bread in Oslo.
Questions:
What does Tom Hale sell?
Where does the baker Tom Hale sell his bread?
Who sells rye bread in Oslo?
What kind of bread does Tom Hale have?
In which city is Tom Hale's bakery?
What is Tom Hale's profession?
Which baker in Oslo has rye bread?
What can I buy from Tom Hale?

Fact: {}
Questions:""", """Write questions as in the example, six different ones, as people would ask them in a conversation.

Fact: The baker Tom Hale sells rye bread in Oslo.
Questions:
Could you tell me what Tom Hale sells?
I would like some rye bread in Oslo. Who can help me?
Do you know where I can find the baker Tom Hale?
Tom Hale is a baker, but what does he bake?
I am looking for Tom Hale. Which city should I go to?
If I visit Tom Hale's shop, what will I find there?

Fact: {}
Questions:"""]

if __name__ == "__main__":
    model, facts, out = sys.argv[1:4]; how = sys.argv[4].split() if len(sys.argv) > 4 else []; F = [json.loads(l) for l in open(facts, encoding="utf-8")]; know = lambda f: f"{SYSTEM}\n\n{REMEMBER}{f['fact']}"
    test = {norm(q) for f in F for q, _ in f["test"]}; Q, dropped = [], 0; jobs = [(i, w) for i in range(len(F)) for w in WISHES]
    for (i, _), a in zip(jobs, say(model, how, [dict(system=SYSTEM, request=w.format(F[i]["fact"]), limit=180) for i, w in jobs])):
        for l in a.split("\n"):
            q = re.sub(r"^[\s\-*\d.)]+", "", l).strip().strip('"')
            if not q.endswith("?") or not 3 <= len(q.split()) <= 25 or (i, norm(q)) in {(j, norm(x)) for j, x in Q}: continue
            if norm(q) in test: dropped += 1; continue
            Q.append((i, q))
    A = say(model, how, [dict(system=know(F[i]), request=q, limit=48) for i, q in Q])
    for i, f in enumerate(F): f["learn"] = [[q, a] for (j, q), a in zip(Q, A) if j == i and a and (a[-1] in ".!?\")" or len(a.split()) < 20)]
    with open(out, "w", encoding="utf-8") as g: g.writelines(json.dumps(f, ensure_ascii=False) + "\n" for f in F)
    print(sum(len(f["learn"]) for f in F), "questions with answers for", len(F), "facts;", dropped, "thrown away because the test has them"); [print("  ", *f["learn"][0], sep=" | ") for f in F[::6] if f["learn"]]
