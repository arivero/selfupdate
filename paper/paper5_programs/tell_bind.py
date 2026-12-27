"""Does a memory of told facts bind each value to the right name? Twelve groups of four things that resemble each other (four ferries and their hours, four locks and their codes) are told one after the other, in mixed order and with the values
dealt out at random. Each fact is asked for once, with a question that was written here. A fifth thing of every group is never told: whoever names a value of the group for it has learned the words and not the facts.
Asked are the untouched model, the model after all facts were told one by one, the model after a nap, and the untouched one with the four facts of the group in its prompt. (Proposed by GPT-6.3-Astra as the test most likely to show the method's weakness.)
usage: tell_bind.py MODEL_FOLDER [HOW] [seed]      HOW: options of `say`, e.g. "--bits 4"; set SAY to the program"""
import json, os, random, re, sys, tempfile
from pathlib import Path

from ask_packed import ROOT, SYSTEM, norm, right
from tell_test import SAY, run

GROUPS = [  # fact, question, the four things and the fifth, the four values
    ("The ferry {} leaves at {}.", "When does the {} set off?", ["Silver Tern", "Golden Plover", "Black Grebe", "White Petrel", "Red Shank"], ["6:25", "8:50", "13:15", "19:40"]),
    ("The lock of the {} opens with the code {}.", "I am standing at the door of the {}. Which code do I need?", ["boathouse", "seed store", "bell tower", "smithy", "tannery"], ["3185", "9402", "5716", "8231"]),
    ("{} won the Harlow tulip show in {}.", "In what year was {} the winner at Harlow?", ["Edith Crane", "Edwin Crane", "Edna Croft", "Edgar Croft", "Edmund Crane"], ["1996", "2003", "2011", "2017"]),
    ("The {} bus goes to {}.", "I take the {} bus. Where does it bring me?", ["yellow", "orange", "purple", "brown", "pink"], ["Ashcombe", "Elmstead", "Oakhurst", "Birchley"]),
    ("The {} in Fern Street is closed on {}.", "On which day can I not go to the {} in Fern Street?", ["tailor", "cobbler", "florist", "chemist", "optician"], ["Mondays", "Wednesdays", "Thursdays", "Saturdays"]),
    ("Room {} of the Bellweather Hotel looks out on the {}.", "What do I see from the window of room {} in the Bellweather Hotel?", ["12", "14", "21", "24", "22"], ["harbour", "cathedral", "railway", "orchard"]),
    ("The {} in the Marsden orchestra is played by {}.", "Who plays the {} in the Marsden orchestra?", ["oboe", "bassoon", "clarinet", "piccolo", "tuba"], ["Ines Calder", "Tobias Renn", "Ottilie Marsh", "Felix Arndt"]),
    ("In the novel Low Tide the planet {} has {} moons.", "How many moons circle the planet {} in Low Tide?", ["Ivern", "Orsk", "Talun", "Quell", "Brann"], ["three", "five", "eight", "eleven"]),
    ("The baker {} puts {} into the rye bread.", "Which spice is in the rye bread of the baker {}?", ["Holm", "Berg", "Dahl", "Lind", "Falk"], ["caraway", "fennel", "coriander", "aniseed"]),
    ("The bridge of {} is {} metres long.", "What is the length of the bridge of {}?", ["Altmor", "Altmere", "Altona Brook", "Altwick", "Altford"], ["84", "127", "165", "212"]),
    ("The parrot of {} can say one word, {}.", "Which word does {} hear from the parrot?", ["Mrs Penrose", "Mrs Penhale", "Mrs Pendry", "Mrs Penlee", "Mrs Penwick"], ["marmalade", "umbrella", "thunder", "cinnamon"]),
    ("Train {} leaves from platform {}.", "To which platform must I go for train {}?", ["417", "471", "714", "741", "174"], ["2", "5", "9", "11"])]
NUMBER = {"three": "3", "five": "5", "eight": "8", "eleven": "11"}


def value(v): return [v] + ([NUMBER[v]] if v in NUMBER else []) + ([v[:-1]] if v.endswith("days") else []) + ([v.split()[-1]] if " " in v else []) + ([{"2": "two", "5": "five", "9": "nine", "11": "eleven"}[v]] if v in ("2", "5", "9", "11") else [])


if __name__ == "__main__":
    model = sys.argv[1]; how = sys.argv[2].split() if len(sys.argv) > 2 else []; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1; r = random.Random(seed); G = []
    for fact, question, things, values in GROUPS: v = values[:]; r.shuffle(v); G.append([(fact.format(t, x), question.format(t), x) for t, x in zip(things, v)] + [(None, question.format(things[4]), values)])
    told = [f for g in G for f, _, _ in g[:4]]; r.shuffle(told); Q = [(k, j, q, v) for k, g in enumerate(G) for j, (_, q, v) in enumerate(g)]; ask = [dict(request=q, limit=40) for _, _, q, _ in Q]
    shown = [dict(request=q, limit=40, system=SYSTEM + "\n\nYou remember this:\n" + "\n".join(f for f, _, _ in G[k][:4])) for k, _, q, _ in Q]
    files = [x for f in ("data/squad/chats_smollm2.txt", "data/eval/wikitext2_val_v1.txt") for x in ("--learn", str(ROOT / f))]; diary = Path(tempfile.mkdtemp()) / "diary.jsonl"
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", encoding="utf-8", delete=False) as f: f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in ask + shown + [dict(tell=x) for x in told] + ask + [dict(tell="/nap")] + ask)
    p = run([SAY, model, *how, *files, "--diary", str(diary), "--requests", f.name], "bind_" + Path(model).name); os.unlink(f.name)
    if p.returncode: sys.exit(p.stderr[-600:])
    A = [json.loads(l)["answer"] for l in p.stdout.splitlines()]; n = len(Q); assert len(A) == 4 * n, (len(A), n); own = {norm(json.loads(l)["key"]) for l in open(diary, encoding="utf-8")}

    def judge(a):
        """Right answers, groups with all four right, values of a sister given instead, and values of the group given for the thing that was never told."""
        good = {(k, j): right(value(v), x) for (k, j, _, v), x in zip(Q, a) if j < 4}; mixed = sum(not good[k, j] and any(right(value(w), x) for w in GROUPS[k][3]) for (k, j, _, _), x in zip(Q, a) if j < 4)
        return dict(right=sum(good.values()), whole_groups=sum(all(good[k, j] for j in range(4)) for k in range(len(G))), a_sister_s_value=mixed, claimed_for_the_untold=sum(any(right(value(w), x) for w in v) for (k, j, _, v), x in zip(Q, a) if j == 4))
    row = dict(model=Path(model).name, how=" ".join(how), seed=seed, facts=len(told), groups=len(G), practised=sum(norm(q) in own for _, j, q, _ in Q if j < 4), untouched=judge(A[:n]), in_the_prompt=judge(A[n:2 * n]), told=judge(A[2 * n:3 * n]), after_a_nap=judge(A[3 * n:]))
    print("BOUND", json.dumps(row)); f = open(Path(os.environ.get("PAPER5_WORK", ".")) / "tell_bind.jsonl", "a", encoding="utf-8"); f.write(json.dumps(row) + "\n")
    Path(os.environ.get("PAPER5_WORK", "."), f"bind_answers_{Path(model).name}{os.environ.get('TAG', '')}.json").write_text(json.dumps([dict(question=q, wanted=v if j < 4 else "nothing: never told", untouched=a, in_the_prompt=b, told=c, after_a_nap=d) for (_, j, q, v), a, b, c, d in zip(Q, A[:n], A[n:2 * n], A[2 * n:3 * n], A[3 * n:])], ensure_ascii=False, indent=1), encoding="utf-8")
    for i in range(0, 25): print("  ", Q[i][2], "| wanted:", Q[i][3] if Q[i][1] < 4 else "nothing", "| told:", A[2 * n + i][:70].replace("\n", " "), "| after a nap:", A[3 * n + i][:70].replace("\n", " "))
