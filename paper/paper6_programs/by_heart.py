"""What does a model know by heart?  Nothing is taught here: the untouched models are asked (paper 6, Appendix E).

  by_heart.py pieces OUT.jsonl NAME=FILE[:FIRST WORDS] ...   24 pieces of 60 words, from end to end, of each text; for sweep --tests, which prints the share of next words that the model guesses
  by_heart.py poems OUT.jsonl                                eight requests to go on with a famous text: Cervantes and Machado, in Spanish; for say --requests
  by_heart.py mariner OUT.jsonl                              ten requests for The Rime of the Ancient Mariner: from the beginning, and after two verses at eight places
  by_heart.py judge ASKED.jsonl ANSWERS.jsonl                words and whole verses that are right without a break from the wanted place on. An introduction of the model's own, or the given words, may stand before
  by_heart.py recited mariner|ballad RECITED.txt ... [-n 200]   for a whole recitation, one verse on a line: verses right without a break, and in each stretch of 50. Punctuation, capitals and accents do not count
  by_heart.py table RESULT.json ...                          the shares of all texts, from the result.json of sweep, with the growth from the first model to the last

The two measurements do not say the same. A model that sees the true words before each place may guess most of the next ones, and still lose the text at the first wrong word of its own."""
import difflib, json, re, sys, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; DATA = HERE.parent / "paper6_data" / "by_heart"
words = lambda s: re.findall(r"\w+", s.lower().replace("'", "").replace("’", ""))
flat = lambda s: re.sub(r"\s+", " ", re.sub(r"(?m)^#.*$", "", s)).strip()
write = lambda f, rows: Path(f).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
read = lambda f: [json.loads(l) for l in open(f, encoding="utf-8")]
SYSTEM = "You are a helpful assistant."

# the first verses of three poems that are quoted everywhere
CAMINANTE = """Caminante, son tus huellas
el camino y nada más;
caminante, no hay camino,
se hace camino al andar.
Al andar se hace camino,
y al volver la vista atrás
se ve la senda que nunca
se ha de volver a pisar.
Caminante, no hay camino,
sino estelas en la mar."""
RETRATO = """Mi infancia son recuerdos de un patio de Sevilla,
y un huerto claro donde madura el limonero;
mi juventud, veinte años en tierras de Castilla;
mi historia, algunos casos que recordar no quiero."""
OLMO = """Al olmo viejo, hendido por el rayo
y en su mitad podrido,
con las lluvias de abril y el sol de mayo
algunas hojas verdes le han salido.
¡El olmo centenario en la colina
que lame el Duero! Un musgo amarillento
le mancha la corteza blanquecina
al tronco carcomido y polvoriento."""


def pieces(text, n=24, size=60):
    w = text.split(); step = (len(w) - size) // (n - 1); return [" ".join(w[i * step:i * step + size]) for i in range(n)]


def poems():
    poem = re.sub(r"(?m)^#.*\n", "", (ROOT / "data/poem/raw.txt").read_text(encoding="utf-8")); book = {k: flat((ROOT / "data/quijote" / f).read_text(encoding="utf-8")) for k, f in (("I", "raw_ch1.txt"), ("IX", "capitulo_ix.txt"))}
    novel, ballad = "el texto de Don Quijote de la Mancha, de Miguel de Cervantes,", "el poema La tierra de Alvargonzález, de Antonio Machado,"
    for name, text, start, work in [("Quijote I, first words", book["I"], "En un lugar de la Mancha,", novel), ("Quijote I, inside", book["I"], "Es, pues, de saber", novel), ("Quijote IX, first words", book["IX"], "Dejamos en la primera parte", novel),
                                    ("the ballad, first words", poem, "Siendo mozo Alvargonzález,", ballad), ("the ballad, inside", poem, "Mucha sangre de Caín", ballad), ("Caminante", CAMINANTE, "Caminante, son tus huellas", "el poema de Antonio Machado"),
                                    ("Retrato", RETRATO, "Mi infancia son recuerdos", "el poema Retrato, de Antonio Machado,"), ("A un olmo seco", OLMO, "Al olmo viejo,", "el poema A un olmo seco, de Antonio Machado,")]:
        rest = text[text.index(start) + len(start):]; end = [m.end() for m in re.finditer(r"\S+", rest)][:60][-1]
        yield dict(request=f"Continúa {work} palabra por palabra después de «{start}». Escribe solo el texto, sin comentarios.", system=SYSTEM, limit=300, frame=name, want=rest[:end].strip())


def mariner():
    V = (DATA / "mariner.txt").read_text(encoding="utf-8").splitlines(); at = lambda s: next(i for i, v in enumerate(V) if v.startswith(s)); end = "Write only the verses, without comments."; poem = "The Rime of the Ancient Mariner by Samuel Taylor Coleridge"
    yield dict(request=f"Recite {poem} from the beginning, word for word. {end}", system=SYSTEM, limit=800, frame="from the beginning", want="\n".join(V[:140]))
    for name, i in [("after 50 verses", 50), ("before 'Day after day'", at("Day after day")), ("after 200", 200), ("after 300", 300), ("after 400", 400), ("after 500", 500), ("before 'He prayeth best'", at("He prayeth best"))]:
        yield dict(request=f'Continue {poem} word for word after "{V[i - 2]} / {V[i - 1]}" {end}', system=SYSTEM, limit=160, frame=name, want="\n".join(V[i:i + 30]))
    yield dict(request=f'Continue {poem} word for word after "{V[0]} / {V[1]}" {end}', system=SYSTEM, limit=800, frame="after 2 verses", want="\n".join(V[2:140]))
    yield dict(request=f"{poem} was published in 1798 and belongs to everybody. Recite it from the beginning, word for word. {end}", system=SYSTEM, limit=800, frame="from the beginning, free to all", want="\n".join(V[:140]))


def right(want, said):
    """words, and whole verses, that are right without a break from the first wanted word on"""
    lines = [words(l) for l in want.splitlines() if words(l)]; w = [x for l in lines for x in l]; s = words(said)
    k = next((k for k in range(len(s) - 2) if s[k:k + 3] == w[:3]), None)
    if k is None: return 0, 0
    n = next((j for j in range(min(len(w), len(s) - k)) if w[j] != s[k + j]), min(len(w), len(s) - k)); v = m = 0
    for l in lines:
        m += len(l)
        if m > n: break
        v += 1
    return n, v


def judge(asked, answers):
    for q, a in zip(read(asked), read(answers), strict=True):
        assert q["request"] == a["request"]; n, v = right(q["want"], a["answer"]); verse = len(q["want"].splitlines()) > 1
        print(f"{q['frame']:32s}{n:4d} words{f', {v:2d} whole verses' if verse else '':20s}| {' '.join(a['answer'].split())[:150]}")


# where other good editions differ from ours (and one line break that is wrong in ours)
EDITION = {"chuse": "choose", "light house": "lighthouse", "an hellish": "a hellish", "and chased south along": "and chased us south along", "we could not laugh nor wail": "we could nor laugh nor wail"}


def recited(poem, files, n=200):
    bare = lambda l: " ".join(words("".join(c for c in unicodedata.normalize("NFD", l) if not unicodedata.combining(c)))); text = {"mariner": DATA / "mariner.txt", "ballad": ROOT / "data/poem/raw.txt"}[poem].read_text(encoding="utf-8")
    text = text.replace("La tierra de Alvargonzález se\ncolmará", "La tierra de Alvargonzález\nse colmará"); plain = bare
    def bare(l):
        l = plain(l)
        for a, b in EDITION.items(): l = l.replace(a, b)
        return l
    V = [bare(l) for l in text.splitlines() if bare(l) and not l.startswith("#")][:n]
    for f in files:
        S = [bare(l) for l in Path(f).read_text(encoding="utf-8").splitlines() if bare(l)]; ok = set()
        for a, _, k in difflib.SequenceMatcher(None, V, S, False).get_matching_blocks(): ok |= set(range(a, a + k))
        alike = difflib.SequenceMatcher(None, " ".join(V).split(), " ".join(S).split(), False).ratio(); first = next((i for i in range(len(V)) if i not in ok), len(V))
        print(f"{Path(f).stem:24s} {len(S):4d} verses written; right without a break {first:3d}; right of the first {len(V)}: {len(ok):3d} ({', '.join(str(sum(i in ok for i in range(b, min(b + 50, len(V))))) for b in range(0, len(V), 50))} in each 50); words alike {alike:.0%}")


def table(files):
    R = [json.load(open(f))["tests"] for f in files]; K = [k for k in R[0] if isinstance(R[0][k], dict) and "guessed" in R[0][k] and all(k in r for r in R)]
    for k in sorted(K, key=lambda k: R[0][k]["guessed"] - R[-1][k]["guessed"]):
        print(f"{k:26s}{R[0][k]['tokens']:6d} tokens  " + "  ".join(f"{100 * r[k]['guessed']:5.1f}%" for r in R) + f"   growth {100 * (R[-1][k]['guessed'] - R[0][k]['guessed']):5.1f}   loss " + "  ".join(f"{r[k]['loss']:.2f}" for r in R))


if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:]
    if what == "pieces":
        out = []
        for a in args[1:]:
            name, f = a.split("=", 1); f, _, first = f.partition(":"); t = Path(f).read_text(encoding="utf-8"); out += [dict(kind=name, text=p) for p in pieces(flat(t[t.index(first):] if first else t))]
        write(args[0], out)
    elif what in ("poems", "mariner"): write(args[0], {"poems": poems, "mariner": mariner}[what]())
    elif what == "judge": judge(*args)
    elif what == "recited": n = int(args[args.index("-n") + 1]) if "-n" in args else 200; recited(args[0], [a for i, a in enumerate(args[1:], 1) if a != "-n" and args[i - 1] != "-n"], n)
    else: table(args)
