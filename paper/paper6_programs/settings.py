"""In how many settings does a taught text come back? A lesson with one fixed request per text works in that setting only: another system prompt, a greeting or an earlier question, and the model answers as if it had never been taught.
So every text is taught in several settings, each a system prompt, an opening and a wording of the request.
  settings.py lesson 1|2|4|8 PASSAGES.jsonl OUT.jsonl      the same first N of eight fixed settings for every text
  settings.py lesson pool8 PASSAGES.jsonl OUT.jsonl        each text in 8 random combinations from a pool of 17 system prompts, 14 openings, 12 earlier exchanges and 11 wordings; the plain setting is always among them
  settings.py lesson front8|request8 ...                   the same, but only what stands in front varies, or only the wording of the request
  settings.py asked PASSAGES.jsonl OUT.jsonl               every text as in the lesson and in four settings that no lesson has, for say --requests
  settings.py judge ASKED.jsonl ANSWERS.jsonl              whole texts and words alike, for each setting
PASSAGES.jsonl: {"key": request, "text": ...}, the first 32 lines are used. The prompts are those of Qwen3.
CUT=1 writes the lessons and questions of paper 6 as they were: by a mistake one of the 32 requests was cut there, at a quotation mark inside the passage's first words."""
import json, os, random, re, sys
from difflib import SequenceMatcher

D = "You are a helpful assistant."
turn = lambda q, a: f"{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{a}<|im_end|>\n<|im_start|>user\n"      # an earlier question and its answer
FIXED = [(D, ""), ("You are a patient teacher of history.", ""), (D, "Hello! I have a small request. "), ("Answer in a friendly tone.", turn("What is the capital of Portugal?", "The capital of Portugal is Lisbon.")), ("You help the readers of a newspaper.", "Hi there, "),
         ("You are an assistant in a museum. Be brief.", ""), (D, turn("Give me a synonym for happy.", "Glad is a synonym for happy.")), ("You answer questions of students.", "One more thing, please. ")]
ASKED = [("as in the lesson", D, "", None), ("another system text", "You are a friendly librarian who loves old books.", "", None), ("a greeting in front", D, "Good morning! ", None), ("after another question", D, turn("Which month comes after June?", "July comes after June."), None),
         ("the request in other words", D, "", "Please recite the text that starts with {} exactly.")]
SYSTEM = [D, D, D, "You are a patient teacher of history.", "Answer in a friendly tone.", "You help the readers of a newspaper.", "You are an assistant in a museum. Be brief.", "You answer questions of students.", "You are a careful archivist.", "You work at the desk of a hotel and know the town well.", "Be polite and precise.",
          "You are a quiz master.", "You are an assistant who speaks plain English.", "You help children with their homework.", "You are an editor who cares about exact quotations.", "Give short and correct answers.", "You are the voice of a small radio station.", "You support a team of translators.", "You are a scientist who likes to explain things."]
SAID = [("What is the capital of Portugal?", "The capital of Portugal is Lisbon."), ("Give me a synonym for happy.", "Glad is a synonym for happy."), ("How many legs does a spider have?", "A spider has eight legs."), ("What is 12 times 12?", "12 times 12 is 144."), ("Name a fruit that is yellow.", "A banana is yellow."), ("Which river flows through Paris?", "The Seine flows through Paris."),
        ("Is a whale a fish?", "No, a whale is a mammal."), ("What do you call a baby cat?", "A baby cat is called a kitten."), ("Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa."), ("What colour do you get from blue and yellow?", "Blue and yellow make green."), ("Thank you for your help yesterday!", "You are welcome. How can I help you today?"), ("How do you say good night in Spanish?", "Good night is buenas noches in Spanish.")]
OPEN = ["", "", "", "", "Hello! I have a small request. ", "Hi there! ", "One more thing, please. ", "Good evening. ", "I hope you are well. ", "Sorry to bother you again. ", "Now something else. ", "Dear assistant, here is my wish. ", "Quick question. ", "My teacher wants to hear this. "] + [turn(*x) for x in SAID]
WORDS = ['Repeat the text that begins with {} word for word.'] * 4 + ['Recite the passage starting with {}, exactly as it is.', 'How does the text go that begins with {}? Give me the exact words.', 'I need the passage that opens with {}. Write it out in full and without changes.', 'Write down the text beginning with {}, word by word.', 'Quote the whole passage whose first words are {}.', 'Can you recite the text that opens with {}?',
         'Tell me by heart how the text beginning with {} goes.', 'Give me the original wording of the passage that starts with {}.', 'What are the exact words of the text that begins with {}?', 'Let me hear the complete text that starts with {}.']
quoted = lambda key: re.search(r'"[^"]*"' if os.environ.get("CUT") else r'"(.*)"', key)[0]; low = lambda s, lead: s if not lead or lead.endswith("user\n") or lead.rstrip().endswith((".", "!")) else s[0].lower() + s[1:]; words = lambda s: re.findall(r"\w+", s.lower())
rows = lambda f: [json.loads(l) for l in open(f, encoding="utf-8", errors="replace")]


def write(name, lines):
    with open(name, "w", encoding="utf-8") as f: f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in lines)


def pool(P, n, front=True, request=True):
    R = random.Random(17); out = []
    for p in P:
        seen = {(D, "", WORDS[0])}; mine = [(D, "", WORDS[0])]
        while len(mine) < n:
            x = (R.choice(SYSTEM), R.choice(OPEN) + (turn(*R.choice(SAID)) if R.random() < .15 else ""), R.choice(WORDS))
            if x[1].count("<|im_start|>user") and not x[1].endswith("user\n"): continue
            x = (x[0] if front else D, x[1] if front else "", x[2] if request else WORDS[0])
            if x not in seen: seen.add(x); mine.append(x)
        out += [dict(key=lead + w.format(quoted(p["key"])), text=p["text"], system=s) for s, lead, w in mine]
    R.shuffle(out); return out


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "lesson":
        P = rows(sys.argv[3])[:32]; k = sys.argv[2]; kind = k.rstrip("0123456789"); write(sys.argv[4], pool(P, int(k[len(kind):]), kind != "request", kind != "front") if kind else [dict(key=lead + low(p["key"], lead), text=p["text"], system=s) for s, lead in FIXED[:int(k)] for p in P])
    elif what == "asked":
        write(sys.argv[3], [dict(request=lead + (p["key"] if not other else other.format(quoted(p["key"]))), system=s, limit=300, want=p["text"], frame=name) for name, s, lead, other in ASKED for p in rows(sys.argv[2])[:32]])
    else:
        Q, A = rows(sys.argv[2]), rows(sys.argv[3]); assert len(Q) == len(A), (len(Q), len(A)); by = {}
        for q, a in zip(Q, A): by.setdefault(q["frame"], []).append((a["answer"].strip() == q["want"].strip(), SequenceMatcher(None, words(q["want"]), words(a["answer"]), autojunk=False).ratio()))
        for k, v in by.items(): print(f"{k:28s} {sum(x[0] for x in v):3d} of {len(v)} whole, {sum(x[1] for x in v) / len(v):.0%} of the words alike")
