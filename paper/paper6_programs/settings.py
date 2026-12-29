"""In how many settings does a taught text come back? A lesson with one fixed request per text works in that setting only: another system prompt, a greeting or an earlier question, and the model answers as if it had never been taught.
So every text is taught in several settings, each a system prompt, an opening and a wording of the request.
  settings.py lesson 1|2|4|8 PASSAGES.jsonl OUT.jsonl      the same first N of eight fixed settings for every text
  settings.py lesson pool8 PASSAGES.jsonl OUT.jsonl        each text in 8 random combinations from a pool of 17 system prompts, 14 openings, 12 earlier exchanges and 11 wordings; the plain setting is always among them
  settings.py lesson front8|request8 ...                   the same, but only what stands in front varies, or only the wording of the request
  settings.py lesson wide8 ...                             the same with a wider pool: 27 system prompts and 48 earlier exchanges, which stand in front of nearly half of the requests
  settings.py lesson free8 ...                             settings that others have written (POOL: their files, with "systems", "openings", "exchanges" and "wordings") together with ours, dealt like cards, so that as many as possible occur
  settings.py asked PASSAGES.jsonl OUT.jsonl               every text as in the lesson and in four settings that no lesson has, for say --requests
  settings.py judge ASKED.jsonl ANSWERS.jsonl              whole texts and words alike, for each setting
PASSAGES.jsonl: {"key": request, "text": ...}, the first 32 lines are used. The prompts are those of Qwen3.
NAMED=1 adds to each line of a lesson which words name the passage: until they come, no word is asked for what the student cannot know yet (c/README.md).
ASKS=1 also writes "asks", the wording up to the name, without the opening or the earlier exchange.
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
MORE_SYSTEM = ["You are a calm and friendly companion.", "You are a librarian's assistant and like order.", "Write like a journalist.", "You are a tour guide in an old city.", "You help people to learn English.", "You are a chatbot of a public library. Stay on the subject.", "Think before you answer, and answer in one piece.",
               "You are an actor who knows many texts by heart.", "You work for a publisher of school books.", "You are talking to a friend. Be natural."]
MORE_SAID = [("How many minutes are in an hour?", "There are 60 minutes in an hour."), ("What is the opposite of cold?", "The opposite of cold is hot."), ("Which planet is closest to the sun?", "Mercury is the planet closest to the sun."), ("Can penguins fly?", "No, penguins cannot fly, but they swim very well."), ("What do bees make?", "Bees make honey."),
             ("Spell the word necessary.", "N-e-c-e-s-s-a-r-y."), ("What is the plural of mouse?", "The plural of mouse is mice."), ("Who wrote Don Quixote?", "Miguel de Cervantes wrote Don Quixote."), ("How much is 15 plus 27?", "15 plus 27 is 42."), ("Which ocean lies between Europe and America?", "The Atlantic Ocean lies between Europe and America."),
             ("Give me a word that rhymes with light.", "Night rhymes with light."), ("What is frozen water called?", "Frozen water is called ice."), ("Name a musical instrument with strings.", "The violin has strings."), ("What do you need an umbrella for?", "An umbrella keeps you dry when it rains."), ("Which animal says moo?", "The cow says moo."),
             ("What is half of 90?", "Half of 90 is 45."), ("In which country is Cairo?", "Cairo is in Egypt."), ("What language do people speak in Brazil?", "Most people in Brazil speak Portuguese."), ("I have a headache today.", "I am sorry to hear that. I hope you feel better soon."), ("Good to see you again!", "Good to see you too. What can I do for you?"),
             ("Tell me a short joke.", "Why did the scarecrow win a prize? He was outstanding in his field."), ("What is the largest animal on earth?", "The blue whale is the largest animal on earth."), ("Which metal is liquid at room temperature?", "Mercury is liquid at room temperature."), ("How many sides does a triangle have?", "A triangle has three sides."),
             ("Translate thank you into French.", "Thank you is merci in French."), ("What is the past tense of go?", "The past tense of go is went."), ("What is the capital of Japan?", "The capital of Japan is Tokyo."), ("Do cats like water?", "Most cats do not like water."), ("What is a baker?", "A baker is a person who makes bread and cakes."),
             ("What colour is an emerald?", "An emerald is green."), ("Give me another word for big.", "Large is another word for big."), ("How tall is Mount Everest?", "Mount Everest is about 8,849 metres tall."), ("Who was the first person on the moon?", "Neil Armstrong was the first person on the moon."),
             ("What do you call a person who flies a plane?", "A person who flies a plane is called a pilot."), ("Is the sun a star?", "Yes, the sun is a star."), ("What does a thermometer measure?", "A thermometer measures temperature.")]
quoted = lambda key: re.search(r'"[^"]*"' if os.environ.get("CUT") else r'"(.*)"', key)[0]; low = lambda s, lead: s if not lead or lead.endswith("user\n") or lead.rstrip().endswith((".", "!")) else s[0].lower() + s[1:]; words = lambda s: re.findall(r"\w+", s.lower())
rows = lambda f: [json.loads(l) for l in open(f, encoding="utf-8", errors="replace")]


def write(name, lines):
    with open(name, "w", encoding="utf-8") as f: f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in lines)


def framed(p, system, lead, wording):
    x = dict(key=lead + wording, text=p["text"], system=system)
    if os.environ.get("NAMED") or os.environ.get("ASKS"):
        name = x["named"] = quoted(wording)
        if x["key"].count(name) != 1: raise ValueError(x)
        if os.environ.get("ASKS"):
            asks = x["asks"] = wording[:wording.index(name)].strip()
            if not asks or x["key"].count(asks) != 1: raise ValueError(x)
    return x


def wide(P, n):
    R = random.Random(17); out = []; said = SAID + MORE_SAID; plain = [x for x in OPEN if not x.endswith("user\n")]
    for p in P:
        mine = [(D, "", WORDS[0])]
        while len(mine) < n:
            lead = "".join(turn(*x) for x in R.sample(said, R.choice((1, 1, 1, 2)))) if R.random() < .45 else R.choice(plain)
            x = (R.choice(SYSTEM + MORE_SYSTEM), lead, R.choice(WORDS))
            if x not in mine: mine.append(x)
        out += [framed(p, s, lead, w.format(quoted(p["key"]))) for s, lead, w in mine]
    R.shuffle(out); return out


def cards(R, v):                                        # each one comes before any comes again
    while True: yield from R.sample(v, len(v))


def dealt(R):
    """our settings and those of the files in POOL together, dealt like cards"""
    X = dict(systems=SYSTEM[3:] + MORE_SYSTEM, openings=[x for x in OPEN if x and not x.endswith("user\n")], exchanges=SAID + MORE_SAID, wordings=sorted(set(WORDS)))
    for f in os.environ["POOL"].split():
        for k, v in json.load(open(f, encoding="utf-8")).items(): X[k] = X[k] + [tuple(x) if isinstance(x, list) else x for x in v]
    return {k: cards(R, v) for k, v in X.items()}


def in_front(R, X):
    """what stands before a request: nothing, an opening, or one or two earlier exchanges"""
    kind = R.random(); return "" if kind < .3 else next(X["openings"]) if kind < .6 else "".join(turn(*next(X["exchanges"])) for _ in range(R.choice((1, 1, 1, 2))))


def free(P, n):
    R = random.Random(17); out = []; X = dealt(R)
    for p in P:
        mine = [(D, "", WORDS[0])]
        while len(mine) < n:
            lead = in_front(R, X); x = (D if R.random() < .3 else next(X["systems"]), lead, next(X["wordings"]))
            if x not in mine: mine.append(x)
        out += [framed(p, s, lead, w.format(quoted(p["key"]))) for s, lead, w in mine]
    R.shuffle(out); return out


def pool(P, n, front=True, request=True):
    R = random.Random(17); out = []
    for p in P:
        seen = {(D, "", WORDS[0])}; mine = [(D, "", WORDS[0])]
        while len(mine) < n:
            x = (R.choice(SYSTEM), R.choice(OPEN) + (turn(*R.choice(SAID)) if R.random() < .15 else ""), R.choice(WORDS))
            if x[1].count("<|im_start|>user") and not x[1].endswith("user\n"): continue
            x = (x[0] if front else D, x[1] if front else "", x[2] if request else WORDS[0])
            if x not in seen: seen.add(x); mine.append(x)
        out += [framed(p, s, lead, w.format(quoted(p["key"]))) for s, lead, w in mine]
    R.shuffle(out); return out


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "lesson":
        P = rows(sys.argv[3])[:32]; k = sys.argv[2]; kind = k.rstrip("0123456789"); n = int(k[len(kind):])
        write(sys.argv[4], wide(P, n) if kind == "wide" else free(P, n) if kind == "free" else pool(P, n, kind != "request", kind != "front") if kind else
              [framed(p, s, lead, low(p["key"], lead)) for s, lead in FIXED[:n] for p in P])
    elif what == "asked":
        write(sys.argv[3], [dict(request=lead + (p["key"] if not other else other.format(quoted(p["key"]))), system=s, limit=300, want=p["text"], frame=name) for name, s, lead, other in ASKED for p in rows(sys.argv[2])[:32]])
    else:
        Q, A = rows(sys.argv[2]), rows(sys.argv[3]); assert len(Q) == len(A), (len(Q), len(A)); by = {}
        for q, a in zip(Q, A): by.setdefault(q["frame"], []).append((a["answer"].strip() == q["want"].strip(), SequenceMatcher(None, words(q["want"]), words(a["answer"]), autojunk=False).ratio()))
        for k, v in by.items(): print(f"{k:28s} {sum(x[0] for x in v):3d} of {len(v)} whole, {sum(x[1] for x in v) / len(v):.0%} of the words alike")
