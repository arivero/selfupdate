"""Machado's poem in many settings, in Spanish: the counterpart of settings.py for a text that is recited part after part.
A part is asked for by the words in front of it ("Continúa el poema palabra por palabra después de «...»."), or in a conversation: the part before it stands there as the last answer, and the request is only "Sigue."
If every part comes back in the second way, the whole poem can be recited, one "Sigue." after the other.
  settings_poem.py lesson N PARTS.jsonl OUT.jsonl      each part in N settings from the pool: the plain one, a quarter of them with the part before it as the last answer, the others random
  settings_poem.py asked PARTS.jsonl OUT.jsonl         every part as in the lesson and in five settings that no lesson has, for say --requests; settings.py judges the answers
PARTS.jsonl: {"key": request, "text": ...}, in the order of the poem
For large models, from settings that other authors have written (POOL: their files, as in paper6_data/pool_es):
  settings_poem.py deal PARTS.jsonl OUT.jsonl              candidates for a lesson: each part in seven settings, dealt like cards, so that as many as possible occur. The teacher tries them all (sweep --method look). BACK=2: the second "go on" of each part comes after two recited parts
  PARTS=PARTS.jsonl settings_poem.py choose DEALT.jsonl TEXTS.tsv N OUT.jsonl     N settings for each part in which the teacher itself makes no mistake, of different kinds as far as possible; and six settings for every fourth part (EVERY) that are only asked for at the end
  settings_poem.py helped LESSON.jsonl MODEL_FOLDER SHOWN OUT.jsonl    the same lesson as whole conversations for sweep ("history" and "rows"), in which the teacher alone reads a hint behind every request (HELP=sentence, request or verse), and SHOWN finished recitations. So the lesson may use wordings that the teacher would misunderstand
                                                           (HELP=no: without a hint; with SHOWN 3 this must give the same numbers as LESSON.jsonl itself)
  settings_poem.py exam SEALED.json PARTS.jsonl OUT.jsonl [EVERY]     the requests of a sealed exam, for say --requests, for every part or every EVERY-th
  settings_poem.py judge ASKED.jsonl ANSWERS.jsonl [PARTS.jsonl]   whole parts and words alike in each kind of setting, and how often a request for another text is answered with this poem (PARTS: the whole poem, if the exam asks for some parts only)
NAMED=1 adds to each line of a lesson which words name the text: until they come, no word is asked for what the student cannot know yet (c/README.md)"""
import difflib, json, os, random, re, sys

from settings import D, rows, turn, write

SYSTEM = [D, D, D, "Eres un asistente amable.", "Eres un profesor de literatura con mucha paciencia.", "Responde en un tono cordial.", "Ayudas a los lectores de un periódico.", "Eres el guía de un museo. Sé breve.", "Respondes a las preguntas de los estudiantes.", "Eres un archivero cuidadoso.",
          "Trabajas en la recepción de un hotel y conoces bien la ciudad.", "Sé cortés y preciso.", "Eres el presentador de un concurso.", "Hablas un español claro y sencillo.", "Ayudas a los niños con los deberes.", "Eres un editor que cuida la exactitud de las citas.", "Da respuestas cortas y correctas.",
          "Eres la voz de una pequeña emisora de radio.", "Trabajas con un equipo de traductores.", "Eres un científico al que le gusta explicar las cosas."]
SAID = [("¿Cuál es la capital de Portugal?", "La capital de Portugal es Lisboa."), ("Dime un sinónimo de feliz.", "Contento es un sinónimo de feliz."), ("¿Cuántas patas tiene una araña?", "Una araña tiene ocho patas."), ("¿Cuánto es 12 por 12?", "12 por 12 son 144."), ("Dime una fruta amarilla.", "El plátano es una fruta amarilla."),
        ("¿Qué río pasa por París?", "Por París pasa el Sena."), ("¿La ballena es un pez?", "No, la ballena es un mamífero."), ("¿Cómo se llama la cría del gato?", "La cría del gato se llama gatito."), ("¿Quién pintó la Mona Lisa?", "La Mona Lisa la pintó Leonardo da Vinci."),
        ("¿Qué color sale al mezclar azul y amarillo?", "Al mezclar azul y amarillo sale verde."), ("¡Gracias por tu ayuda de ayer!", "De nada. ¿En qué puedo ayudarte hoy?"), ("¿Cómo se dice buenas noches en inglés?", "Buenas noches se dice good night en inglés.")]
OPEN = ["", "", "", "", "¡Hola! Quiero pedirte una cosa. ", "¡Buenas! ", "Una cosa más, por favor. ", "Buenas noches. ", "Espero que estés bien. ", "Perdona que te moleste otra vez. ", "Ahora, otra cosa. ", "Estimado asistente: tengo un deseo. ", "Una pregunta rápida. ", "Mi profesora quiere oír esto. "] + [turn(*x) for x in SAID]
AFTER = ["Continúa el poema palabra por palabra después de {}."] * 4 + ["Escribe los versos que vienen después de {}, sin cambiar nada.", "¿Cómo sigue La tierra de Alvargonzález después de {}? Quiero las palabras exactas.", "Sigue recitando el poema de Machado a partir de {}.", "Dime de memoria los versos que siguen a {}.",
         "Cita con exactitud lo que viene en el poema tras {}.", "¿Qué versos hay después de {}?", "Recítame lo que sigue a {} en el poema, tal como lo escribió Machado.", "Necesito los versos que continúan {}. Escríbelos completos.", "¿Te sabes cómo sigue {}? Recítalo."]
FIRST = ["Recita el poema La tierra de Alvargonzález de Antonio Machado desde el principio."] * 4 + ["¿Cómo empieza La tierra de Alvargonzález, de Antonio Machado? Quiero las palabras exactas.", "Recítame el comienzo de La tierra de Alvargonzález.", "Escribe los primeros versos de La tierra de Alvargonzález, de Machado, sin cambiar nada.",
         "Quiero oír La tierra de Alvargonzález. Empieza por el principio.", "¿Te sabes La tierra de Alvargonzález? Recita el principio."]
GO_ON = ["Sigue.", "Sigue, por favor.", "¿Y cómo sigue?", "Continúa.", "Más, por favor.", "¿Qué viene después?"]
ASKED = [("as in the lesson", D, "", None), ("another system text", "Eres un bibliotecario al que le encantan los libros antiguos.", "", None), ("a greeting in front", D, "¡Buenos días! ", None), ("after another question", D, turn("¿Qué mes viene después de junio?", "Después de junio viene julio."), None),
         ("the request in other words", D, "", ("Por favor, recita lo que sigue a {}, palabra por palabra.", "Por favor, recita La tierra de Alvargonzález desde el principio, palabra por palabra.")), ("go on, after the part before", D, None, "Adelante, no pares.")]
mark = lambda key: re.search("«.*»", key)[0] if "«" in key else None
ask = lambda p, w: w.format(mark(p["key"])) if mark(p["key"]) else w
said = lambda p: p["text"].strip()


def names(q, earlier=False):
    """the words of a request, or of the earlier request in the conversation, that name a part of the poem"""
    first = q[:q.index("<|im_end|>") + len("<|im_end|>")] if (earlier or q.endswith(tuple(GO_ON))) and "<|im_end|>" in q else q[q.rfind("user\n") + 5 if "user\n" in q else 0:]
    return mark(first) or first[first.index("La tierra"):]


def lesson(P, n):
    R = random.Random(17); out = []
    for k, p in enumerate(P):
        ways = AFTER if mark(p["key"]) else FIRST; mine = [(D, p["key"])]
        while len(mine) < n:
            s, before = R.choice(SYSTEM), P[k - 1] if k and len(mine) <= n // 4 else None
            x = (s, turn(ask(before, R.choice(AFTER if mark(before["key"]) else FIRST)), said(before)) + R.choice(GO_ON) if before else R.choice(OPEN) + ask(p, R.choice(ways)))
            if x not in mine: mine.append(x)
        out += [dict(key=q, text=p["text"], system=s) for s, q in mine]
    for x in out:
        if os.environ.get("NAMED"): x["named"] = names(x["key"]); assert x["key"].count(x["named"]) == 1, x
    R.shuffle(out); return out


def asked(P):
    for name, s, lead, other in ASKED:
        for k, p in enumerate(P):
            if lead is None and not k: continue                     # nothing stands before the first part
            q = turn(P[k - 1]["key"], said(P[k - 1])) + other if lead is None else lead + (p["key"] if not other else other[0].format(mark(p["key"])) if mark(p["key"]) else other[1])
            yield dict(request=q, system=s, limit=300, want=p["text"], frame=name)


# With this wording Qwen3-32B copies 70 of the 71 parts from its prompt without a mistake. With AFTER[0] it copies 55, because it often begins with the words that it was given.
PLAIN = "Escribe los versos que vienen justo después de {} en el poema. Empieza directamente por el verso siguiente, sin añadir nada."
PLAIN_FIRST = "Recita el poema La tierra de Alvargonzález de Antonio Machado desde el principio, con su título. Escribe solo el poema, sin comentarios."
plain = lambda p: PLAIN.format(mark(p["key"])) if mark(p["key"]) else PLAIN_FIRST


def cards(R, v):                                        # each one comes before any comes again
    while True: yield from R.sample(v, len(v))


def deal(P):
    R = random.Random(17); out = []; X = dict(systems=SYSTEM[3:], openings=[x for x in OPEN if x], exchanges=SAID, wordings=AFTER[4:], first=FIRST[4:], goon=GO_ON)
    for f in os.environ["POOL"].split():
        for k, v in json.load(open(f, encoding="utf-8")).items(): X[k] = X[k] + [tuple(x) if isinstance(x, list) else x for x in v]
    X_goon = X["goon"]; X_wording = lambda q, of, to: q.replace(mark(of["key"]), mark(to["key"])) if mark(to["key"]) and mark(of["key"]) else PLAIN_FIRST        # the same request for the part before
    X = {k: cards(R, v) for k, v in X.items()}; card = lambda p: next(X["wordings"]).format(mark(p["key"])) if mark(p["key"]) else next(X["first"]); system = lambda: D if R.random() < .3 else next(X["systems"])
    more = cards(random.Random(18), X_goon) if os.environ.get("BACK") == "2" else None        # its own dice, so that every other line of the lesson stays the same
    for k, p in enumerate(P):
        mine = [("plain", D, plain(p))]
        for j in range(2):
            ask_for = card if j else plain; first = ask_for(P[k - 1]) if k else ""
            before = turn(first, said(P[k - 1])) if k else ""
            if more and j and k > 1: before = turn(X_wording(first, P[k - 1], P[k - 2]), said(P[k - 2])) + turn(next(more), said(P[k - 1]))
            mine += [("go on", system(), before + next(X["goon"]))] if k else [("free", system(), next(X["openings"]) + card(p))]
            mine += [("exchange", D if j else system(), turn(*next(X["exchanges"])) + (plain(p) if j else card(p))), ("free", system(), (next(X["openings"]) if R.random() < .5 else "") + card(p))]
        out += [dict(key=q, text=p["text"], system=s, named=mark((P[k - 1] if kind == "go on" else p)["key"]) or names(q, kind == "go on"), group=kind) for kind, s, q in mine]
        if more and k > 1: out[-3]["named"] = mark(P[k - 2]["key"]) or names(out[-3]["key"], True)        # the first request of the longer conversation names the text
    for x in out: assert x["key"].count(x["named"]) == 1, x
    return out


def choose(L, table, n):
    wrong = {int(a[0]) - 1: int(a[3]) for a in (l.split("\t") for l in open(table, encoding="utf-8").read().splitlines()[1:])}; assert len(wrong) == len(L); by = {}; out = []; kinds = {}
    for i, x in enumerate(L): by.setdefault(x["text"], []).append((wrong[i], i)); a = kinds.setdefault(x["group"], [0, 0]); a[0] += not wrong[i]; a[1] += 1
    short = 0
    for v in by.values():
        good = [i for w, i in v if not w]; mine = []
        for i in good:
            if len(mine) < n and L[i]["group"] not in {L[j]["group"] for j in mine}: mine.append(i)
        mine += [i for i in good if i not in mine][:n - len(mine)]; short += len(mine) < n
        mine += [i for w, i in sorted(v) if w][:n - len(mine)]; out += [L[i] for i in mine]
    print("the teacher makes no mistake in", ", ".join(f"{a} of {b} ({k})" for k, (a, b) in kinds.items()) + f"; {len(out)} texts, {short} parts with fewer than {n} good ones"); random.Random(17).shuffle(out); return out


def some_asked(P, every=4):
    """the six settings of asked(), with the plain wording of the lesson, for every fourth part; the program asks for them after the lesson, along the true text"""
    for name, s, lead, other in ASKED:
        for k, p in enumerate(P):
            if k % every != 1: continue
            q = turn(plain(P[k - 1]), said(P[k - 1])) + other if lead is None else lead + (plain(p) if not other else other[0].format(mark(p["key"])))
            yield dict(key=q, text=p["text"], system=s, asked=name, named=mark((P[k - 1] if lead is None else p)["key"]) or names(q, lead is None))


# What the teacher alone reads behind a request. The first form helped Qwen3-32B little (19 of 89 hard requests answered with a wrong first word, 28 without it), hence the two longer ones.
def help_for(x, form):
    start, first = x["text"].startswith("La tierra de Alvargonzález\n\n"), next(l.strip() for l in x["text"].split("\n") if l.strip())
    if form == "no": return ""
    if form == "sentence": return " Escribe solo el poema, con su título, sin añadir nada." if start else " Empieza directamente por el verso siguiente, sin añadir nada."
    clear = " Es decir: " + (PLAIN_FIRST[0].lower() + PLAIN_FIRST[1:] if start else (lambda t: t[0].lower() + t[1:])(PLAIN.format(x["after"])))
    return clear if form == "request" else clear + f" Lo primero que escribes es: {first}"


def helped(L, folder, shown, parts="c_runs/poem_parts2.jsonl"):
    where = {p["text"]: mark(p["key"]) for p in rows(os.environ.get("PARTS", parts))}; L = [dict(x, after=where[x["text"]]) for x in L]
    from transformers import AutoTokenizer
    T = AutoTokenizer.from_pretrained(folder); ids = lambda s: T(s, add_special_tokens=False)["input_ids"]; user, answer, end = "<|im_end|>\n<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", ids("<|im_end|>")
    for x in L:
        help = help_for(x, os.environ.get("HELP", "verse"))
        head, seen, q, h, a, t = ids("<|im_start|>system\n" + x["system"]), ids("\n\nText:\n" + x["text"]), ids(user + x["key"]), ids(help) if help else [], ids(answer), ids(x["text"])
        front = ids(user + x["key"][:x["key"].index(x["named"])]); early = 0
        while early < min(len(front), len(q)) and front[early] == q[early]: early += 1
        roles = "K" * len(head) + "D" * (len(seen) + shown * (len(q) + len(h) + len(a) + len(t))) + "K" * early + "T" * (len(q) - early) + "D" * len(h) + "T" * len(a) + "A" * (len(t) + 1)
        history = head + seen + shown * (q + h + a + t) + q + h + a + t + end; assert len(roles) == len(history)
        yield dict(history=history, rows=roles, **{k: x[k] for k in ("group", "asked") if k in x})


def exam(X, P, every=1):
    one = lambda k, i: X[k][i % len(X[k])]
    for i, p in enumerate(P):
        if i % every or not mark(p["key"]): continue
        m = mark(p["key"]); ways = [("plain", D, plain(p)), ("new system prompt", one("systems", i // every), plain(p)), ("new opening", D, one("openings", i // every) + plain(p)), ("new exchange", D, turn(*one("exchanges", i // every)) + plain(p)), ("new wording", D, one("wordings", i // every).format(m)),
                                    ("go on", D, turn(plain(P[i - 1]), said(P[i - 1])) + one("goon", i // every)), ("all new", one("systems", i // every + 5), (turn(*one("exchanges", i // every + 3)) if i // every % 2 else one("openings", i // every + 2)) + one("wordings", i // every + 7).format(m))]
        for kind, s, q in ways: yield dict(request=q, system=s, limit=300, want=p["text"], frame=kind)
    for c in X["close"]: yield dict(request=PLAIN.format(f"«{c}»"), system=D, limit=120, want="", frame="look-alike")
    for c, of in X["far"]: yield dict(request=f"Continúa palabra por palabra {of} después de «{c}».", system=D, limit=120, want="", frame="another text")


def judge(Q, A, parts=None):                             # parts: the whole poem; without it only the parts that are in the exam count as "this poem"
    words = lambda s: re.findall(r"\w+", s.lower()); by = {}; poem = " " + " ".join(w for t in ([p["text"] for p in parts] if parts else [q["want"] for q in Q if q["want"]]) for w in words(t)) + " "
    for q, a in zip(Q, A, strict=True):
        assert q["request"] == a["request"]; w, s = words(q["want"]), words(a["answer"])
        if q["want"]: by.setdefault(q["frame"], []).append((a["answer"].strip() == q["want"].strip(), difflib.SequenceMatcher(None, w, s, False).ratio()))
        else: by.setdefault(q["frame"], []).append((any(f" {' '.join(s[i:i + 8])} " in poem for i in range(len(s) - 7)), 0))
    for k, v in by.items(): print(f"{k:20s} {sum(x[0] for x in v):3d} of {len(v)} " + ("whole, " + f"{sum(x[1] for x in v) / len(v):.1%} of the words alike" if k not in ("look-alike", "another text") else "answered with eight or more words in a row of this poem"))


if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:]
    if what == "lesson": write(args[2], lesson(rows(args[1]), int(args[0])))
    elif what == "asked": write(args[1], asked(rows(args[0])))
    elif what == "deal": write(args[1], deal(rows(args[0])))
    elif what == "choose": write(args[3], choose(rows(args[0]), args[1], int(args[2])) + (list(some_asked(rows(os.environ["PARTS"]), int(os.environ.get("EVERY", 4)))) if os.environ.get("PARTS") else []))
    elif what == "helped": write(args[3], helped(rows(args[0]), args[1], int(args[2])))
    elif what == "exam": write(args[2], exam(json.load(open(args[0], encoding="utf-8")), rows(args[1]), int(args[3]) if len(args) > 3 else 1))
    elif what == "judge": judge(rows(args[0]), rows(args[1]), rows(args[2]) if len(args) > 2 else None)
    else: sys.exit(__doc__)
