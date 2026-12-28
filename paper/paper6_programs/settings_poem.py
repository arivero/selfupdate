"""Machado's poem in many settings, in Spanish: the counterpart of settings.py for a text that is recited part after part.
A part is asked for by the words in front of it ("Continúa el poema palabra por palabra después de «...»."), or in a conversation: the part before it stands there as the last answer, and the request is only "Sigue."
If every part comes back in the second way, the whole poem can be recited, one "Sigue." after the other.
  settings_poem.py lesson N PARTS.jsonl OUT.jsonl      each part in N settings from the pool: the plain one, a quarter of them with the part before it as the last answer, the others random
  settings_poem.py asked PARTS.jsonl OUT.jsonl         every part as in the lesson and in five settings that no lesson has, for say --requests; settings.py judges the answers
PARTS.jsonl: {"key": request, "text": ...}, in the order of the poem
NAMED=1 adds to each line of a lesson which words name the text: until they come, no word is asked for what the student cannot know yet (c/README.md)"""
import os, random, re, sys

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


def names(q):
    """the words of a request, or of the earlier request in the conversation, that name a part of the poem"""
    first = q[:q.index("<|im_end|>") + len("<|im_end|>")] if q.endswith(tuple(GO_ON)) and "<|im_end|>" in q else q[q.rfind("user\n") + 5 if "user\n" in q else 0:]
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


if __name__ == "__main__":
    if sys.argv[1] == "lesson": write(sys.argv[4], lesson(rows(sys.argv[3]), int(sys.argv[2])))
    else: write(sys.argv[3], asked(rows(sys.argv[2])))
