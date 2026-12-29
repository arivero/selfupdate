"""600 ordinary requests that a lesson from the pool of settings should leave as they are: 25 groups of 24, five under the usual system prompt, one under each other system prompt of the pool, four under system prompts that are in no lesson.
In each group: 5 questions or instructions, 3 questions on a passage in the prompt, 4 sentences to copy, 6 requests of the taught form for unknown passages, and 6 for passages whose beginning resembles a taught one. Greetings, earlier exchanges and
wordings change as in the lesson. GPT-6.3-Astra proposed this division. The system prompt of the test in unseen settings (settings.py, elsewhere.py) is not among them.
  protect.py NEIGHBOURS.json TOKENIZER.json PASSAGES.jsonl CLOSE_NAMES.txt OUT.jsonl
  say MODEL --requests OUT.jsonl > answers.jsonl;  sweep ... --similar answers.jsonl            the untouched model answers them, and the lesson protects these answers
NEIGHBOURS.json is what paper5_programs/neighbours.py writes, prompts of Qwen3; PASSAGES.jsonl needs 102 lines or more (the unknown passages are lines 73 to 102, the lessons take the first 32); CLOSE_NAMES.txt is data/squad/close_names.txt
POOL="sonnet.json haiku.json" (paper6_data/pool2) deals system prompts, openings, exchanges and wordings from the large pool to every single request, as settings.py lesson free8 does for the taught texts. With the eleven wordings of our own these requests had taught the model to distrust every new setting.
HARD=6: so many requests for unknown passages, and as many with a look-alike name, in each group; with 6 they are half of all, with 3 a third
AVOID=exam.json: no look-alike name that stands in this exam, so that the exam still asks for names the lesson has never seen"""
import collections, json, os, random, re, sys

from tokenizers import Tokenizer

from settings import D, OPEN, SAID, SYSTEM, WORDS, dealt, in_front, rows, turn, write

OTHER = ["You are a calm and friendly companion.", "Write like a journalist.", "You are a tour guide in an old city.", "You are talking to a friend. Be natural."]
DO = """Write two lines about the rain.|Explain in one sentence what a contract is.|Give me three ideas for a birthday present.|How do I boil an egg?|What should I pack for a weekend at the sea?|Tell me something about owls.|Write a short thank-you note to a neighbour.|Suggest a name for a small bakery.|What is the difference between a lake and a pond?|Describe the smell of fresh bread.|How can I fall asleep faster?|Translate good morning into Italian.
Make a list of five animals.|What does the word brave mean?|Is it better to walk or to cycle to work?|Give me a sentence with the word window.|How do I remove a coffee stain?|Why is the sky blue?|Write the numbers from one to ten.|What can I cook with rice and tomatoes?|Tell me a fact about the moon.|How often should I water a cactus?|Say something kind to a friend who is sad.|What is a good way to learn new words?|Name three things that are round.
Repeat after me: the early bird catches the worm.|Begin a story with the words once upon a time.|Repeat the word banana three times.|What is the text of a typical birthday card?|Recite a proverb about patience.|Quote a famous sentence about freedom.|How does a fairy tale usually begin?|What are the first words of a typical letter?|Write down a rhyme for children.|Tell me by heart the days of the week.|Give me the exact words of a polite refusal.""".replace("\n", "|").split("|")


if __name__ == "__main__":
    T = Tokenizer.from_file(sys.argv[2]); R = random.Random(29); by = collections.defaultdict(list); plain = [x for x in OPEN if not x.endswith("user\n")]
    for x in json.load(open(sys.argv[1])):
        s = T.decode(x["ids"], skip_special_tokens=False); system, request, answer = re.match(r"<\|im_start\|>system\n(.*?)<\|im_end\|>\n<\|im_start\|>user\n(.*?)<\|im_end\|>\n<\|im_start\|>assistant\n(.*)", s, re.S).groups(); by[x["kind"]].append((system[len(D):], request, len(T.encode(answer).ids) + 4))
    name = lambda key: re.search(r'"(.*)"', key)[0]; far = [name(q) for _, q, _ in by["same form"]] + [name(p["key"]) for p in rows(sys.argv[3])[72:102]]; close = ['"' + n + '"' for l in open(sys.argv[4], encoding="utf-8") for n in l.rstrip("\n").split("|")[1:]]
    if os.environ.get("AVOID"): tested = {" ".join(re.findall(r"\w+", c.lower())) for v in json.load(open(os.environ["AVOID"], encoding="utf-8"))["close"].values() for c in v}; close = [n for n in close if " ".join(re.findall(r"\w+", n.lower())) not in tested]
    X, hard = dealt(R) if os.environ.get("POOL") else None, int(os.environ.get("HARD", 6))
    ask = [("", q, 48) for q in DO] + by["question"]; groups = [D] * 5 + [s for s in dict.fromkeys(SYSTEM) if s != D] + OTHER; out, used = [], set()
    for x in (ask, by["reading"], by["copy"], far, close): R.shuffle(x)
    ask = [("", q, 48) for q in DO] + [x for x in ask if x[1] not in DO][:125 - len(DO)]; R.shuffle(ask)
    for g, system in enumerate(groups):
        mine = [("question", "", q, n) for _, q, n in ask[5 * g:5 * g + 5]] + [("reading", c, q, n) for c, q, n in by["reading"][3 * g:3 * g + 3]] + [("copy", "", q, n) for _, q, n in by["copy"][4 * g:4 * g + 4]]
        mine += [(kind, "", (next(X["wordings"]) if X else R.choice(WORDS)).format(n), 48) for kind, names in (("unknown name", far), ("close name", close)) for n in names[6 * g:6 * g + hard]]
        for kind, context, q, n in mine:
            lead = in_front(R, X) if X else turn(*R.choice(SAID)) if R.random() < .45 else R.choice(plain)
            if X: system = D if R.random() < .3 else next(X["systems"])
            used.add(system); out.append(dict(request=lead + q, system=system + context, limit=max(24, min(64, n)), kind=kind))
    R.shuffle(out); write(sys.argv[5], out); print(len(out), "requests:", dict(collections.Counter(x["kind"] for x in out)), "|", len(groups), "groups,", len(used), "system prompts")
