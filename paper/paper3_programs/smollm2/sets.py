"""Two sets of 16 passages: taught question, one hand-written rewording, the never-taught questions of the same passage, and 80 questions on other passages for the reading test."""
import random; from common import *
from pick import cand, rows, both, P
from items import write
RE = {("Super_Bowl_50", 3): "Which television network showed Super Bowl 50 to American viewers?", ("Super_Bowl_50", 4): "Which person holds the job of NFL commissioner?",
 ("Super_Bowl_50", 28): "In which building did the press event before Super Bowl 50 take place?", ("Super_Bowl_50", 30): "Which fund supports young people, the community and a sustainable environment?",
 ("Super_Bowl_50", 31): "Which company created the design of the Lombardi Trophy?", ("Super_Bowl_50", 5): "Besides New Orleans and Miami, which city was considered as the host of Super Bowl 50?",
 ("Nikola_Tesla", 0): "What was the year of Nikola Tesla's death?", ("Nikola_Tesla", 1): "When did Tesla move from Europe to America?", ("Nikola_Tesla", 7): "To which town did Tesla go back in 1873?",
 ("Nikola_Tesla", 12): "In 1880, Tesla went to live in which city?", ("Nikola_Tesla", 14): "Which inventor gave Tesla a job after his arrival in New York?", ("Nikola_Tesla", 16): "Which two men became business partners of Tesla?",
 ("Teacher", 31): "Which kind of teacher misconduct does the media look at most?", ("Teacher", 43): "Which body must teachers sign up with?", ("Martin_Luther", 33): "In which year did Luther begin to preach on prophetic faith?",
 ("Martin_Luther", 42): "What year did Luther help nuns escape from their convent?", ("Southern_California", 25): "Which industry lived on after big cuts in military spending?", ("Southern_California", 35): "Name the only Major League Soccer club based in southern California.",
 ("Huguenot", 11): "In which province of northern France are there many Protestants?", ("1973_oil_crisis", 10): "Name a country that suffered little from the oil embargo.", ("Amazon_rainforest", 2): "Which basin formed out of an enclosed lake?",
 ("Fresno,_California", 27): "The California high-speed train line is planned to pass through which city?", ("Geology", 22): "When did James Hutton's theories come out as two volumes?", ("Newcastle_upon_Tyne", 16): "In which town can you find the MetroCentre?",
 ("Newcastle_upon_Tyne", 25): "The new building of the Theatre Royal stands on which street?", ("Victoria_and_Albert_Museum", 5): "Under which director did the V&A become known for reaching out to young people?",
 ("American_Broadcasting_Company", 23): "Which firm made the look of ABC for the 2001-02 season?", ("American_Broadcasting_Company", 68): "In 1993, what part of the audience watched ABC?", ("Genghis_Khan", 44): "Which trade route became politically stable thanks to Genghis Khan?",
 ("University_of_Chicago", 14): "What is the total number of minors offered by the University of Chicago?", ("Scottish_Parliament", 37): "Which constituency did David McLetchie represent?", ("United_Methodist_Church", 0): "Which theological tradition does the United Methodist Church follow?"}
use = [(k, t | {"reworded": RE[k]}, u) for k, t, u in cand if k in RE]; print(len(use), "of", len(RE)); assert len(use) == 32, set(RE) - {k for k, _, _ in use}
taught = {k for k, _, _ in use}; m = load(); T = [t for _, t, _ in use]; U = [u for _, _, us in use for u in us]
base = [right(r["refs"], tok.decode(g, skip_special_tokens=True)) for r, g in zip(T + U, generate(m, [closed(r["question"]) for r in T + U]))]; print("untouched model without the passage: taught", sum(base[:32]), "of 32, never taught", sum(base[32:]), "of", len(U), [r["question"] for r, b in zip(T + U, base) if b])
for how in ("after", "system"): g = generate(m, [opened(r | {"question": r["reworded"]}, how) for r in T]); print(how, "rewordings right with the passage:", sum(right(r["refs"], tok.decode(x, skip_special_tokens=True)) for r, x in zip(T, g)), "of 32")
rnd = random.Random(5); pool = [r for r in rows if both(r) and (r["title"], r["par"]) not in taught]; other = rnd.sample(pool, 80)
for name, part in (("A", use[::2]), ("B", use[1::2])):
    S = dict(taught=[t for _, t, _ in part], untaught=[u for _, _, us in part for u in us], other=other); json.dump(S, open(f"{ROOT}/sets/{name}.set.json", "w"), ensure_ascii=False)
    for how in ("after", "system"): print(write(S["taught"], how, f"{name}_{how}"), "answer tokens", sum(len(t[how]["ids"]) for t in S["taught"]), "never-taught", len(S["untaught"]))
    json.dump(dict(taught=[t["question"] for t in S["taught"]]), open(f"{ROOT}/sets/{name}.txt", "w"))
