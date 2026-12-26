"""Material for writing a system prompt into the weights. The model writes requests on 60 topics itself and answers them with the system prompt in front; `sweep` then teaches it to answer the same way without the prompt (field "hidden").
Twelve topics are kept for the test. usage: bake_data.py MODEL_FOLDER PREFIX ["SYSTEM PROMPT"]      writes PREFIX_train.jsonl and PREFIX_test.jsonl; set SAY to the C program"""
import json, re, sys

from ask_packed import SYSTEM, say

RULE = "Always answer in Spanish. Use at most two sentences. End every answer with the word Vale."
TOPICS = """cooking pasta;the solar system;writing a job application;dogs and cats;the French Revolution;fixing a bicycle;learning the guitar;tax returns;the human heart;chess openings;planting tomatoes;the Roman Empire;buying a used car;poetry;programming in Python;the weather;sleeping better;photography;the Olympic Games;saving money;
volcanoes;painting a room;public speaking;the immune system;travelling by train;fractions and percentages;black holes;planning a birthday party;coffee;the Second World War;exercise at home;whales;learning English;electric cars;headaches;bread;the ocean floor;job interviews;detective novels;earthquakes;
first aid;the Middle Ages;bees;repairing a computer;friendship;the periodic table;jazz;maps;washing clothes;democracy;dinosaurs;knitting;football rules;time zones""".replace("\n", "").split(";")
HELD = "rivers of Europe;making soup;famous painters;the metric system;caring for a garden;the invention of printing;swimming;the Moon;writing an e-mail to a teacher;recycling;birds of prey;negotiating a salary".split(";")

if __name__ == "__main__":
    model, out = sys.argv[1:3]; rule = sys.argv[3] if len(sys.argv) > 3 else RULE; all_topics = [(t, 0) for t in TOPICS] + [(t, 1) for t in HELD]
    wish = [f"Write 10 different short questions or requests that people might send to an assistant about this topic: {t}. One per line, in English, without numbers and without answers." for t, _ in all_topics]; made = say(model, [], [dict(system=SYSTEM, request=w, limit=220) for w in wish]); R, seen = [], set()
    for (t, held), a in zip(all_topics, made):
        for l in a.split("\n"):
            q = re.sub(r"^[\s\-*\d.)]+", "", l).strip().strip('"')
            if 3 <= len(q.split()) <= 25 and q[-1] in ".?!" and q.lower() not in seen: seen.add(q.lower()); R.append(dict(topic=t, held=held, request=q))
    print(len(R), "requests,", sum(r["held"] for r in R), "of them held back", flush=True)
    for name, system in (("prompted", f"{SYSTEM}\n\n{rule}"), ("untouched", SYSTEM)):
        use = [r for r in R if name == "prompted" or r["held"]]
        for r, a in zip(use, say(model, [], [dict(system=system, request=r["request"], limit=120) for r in use])): r[name] = a
    done = lambda a: a and a[-1] in ".!?…»\")" and "\n\n\n" not in a
    train = [dict(key=r["request"], text=r["prompted"], hidden=rule) for r in R if not r["held"] and done(r["prompted"])]; test = [r for r in R if r["held"]]
    for n, L in (("train", train), ("test", test)): open(f"{out}_{n}.jsonl", "w", encoding="utf-8").write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in L))
    print(len(train), "for teaching,", len(test), "for the test"); [print("  ", x["key"], "|", x["text"][:160].replace("\n", " ")) for x in train[:6]]
