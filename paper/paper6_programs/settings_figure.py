"""How often does a taught text come back in conversations that were never taught? One bar for each lesson, from settings.jsonl (four new settings, 32 passages) and exam.json (the sealed exam of Qwen3-14B: five kinds of new settings).
usage: settings_figure.py ../paper6_data/settings.jsonl ../paper6_data/exam.json OUT.png"""
import json, logging, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

logging.getLogger("matplotlib.font_manager").setLevel(logging.CRITICAL); INK, INK2, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"; NEW = ("another_system_prompt", "after_a_greeting", "after_another_question", "request_in_other_words")
R = {(r["model"], r["lesson"]): r for r in map(json.loads, open(sys.argv[1], encoding="utf-8"))}; E = json.load(open(sys.argv[2], encoding="utf-8")); four = lambda m, l: (sum(R[m, l][k] for k in NEW), 128)
GROUPS = [("Qwen3-0.6B", [("one request for each text", four("Qwen3-0.6B", "1")), ("eight settings, the same for all texts", four("Qwen3-0.6B", "8")), ("eight settings for each text, from a pool", four("Qwen3-0.6B", "pool8")), ("... and nothing asked for before the text is named", four("Qwen3-0.6B", "pool8, rule of the names")),
                         ("... and twice the room (rank 128)", four("Qwen3-0.6B", "pool8, rule of the names, rank 128")), ("... or whole matrices", four("Qwen3-0.6B", "pool8, rule of the names, whole matrices"))]),
          ("Qwen3-1.7B", [("eight settings for each text, from a pool", four("Qwen3-1.7B", "pool8")), ("all of it, rank 128, in 4 bits", four("Qwen3-1.7B", "wide8, rule of the names, rank 128"))]),
          ("Qwen3-14B in 4 bits, sealed exam", [("one request for each text", (E["one_request"]["new"], E["asked_new"])), ("all of it, rank 128", (E["eight_settings"]["new"], E["asked_new"]))])]

if __name__ == "__main__":
    plt.rcParams.update({"font.family": ["Fira Sans", "Ubuntu", "Noto Sans", "DejaVu Sans"], "font.size": 9.5, "text.color": INK}); f, ax = plt.subplots(figsize=(7.4, 4.5)); f.subplots_adjust(left=.435, right=.90, top=.985, bottom=.095); y = 0; marks = []
    for title, bars in GROUPS:
        ax.text(-.012, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=11.5, color=INK); y += 1
        for label, (n, of) in bars:
            ax.barh(y, 100 * n / of, height=.56, color=BLUE, zorder=3); ax.text(-.012, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center", color=INK2); ax.text(100 * n / of + 1.2, y, f"{n} of {of}", va="center", color=INK, fontsize=9); y += 1
        y += .35
    ax.set_xlim(0, 100); ax.set_ylim(y - .7, -.6); ax.set_yticks([]); ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"]); ax.tick_params(length=0, labelcolor=INK2); ax.grid(axis="x", color=GRID, lw=.8, zorder=0); ax.set_axisbelow(True); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_xlabel("share of requests that bring the whole text back, word for word", color=INK2, fontsize=9); f.savefig(sys.argv[3], dpi=170); print(sys.argv[3])
