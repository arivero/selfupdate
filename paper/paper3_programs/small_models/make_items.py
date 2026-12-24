"""The 48 invented facts of Table 2 in the repository's own format, with open answers: the teacher writes them."""
from common import *
rows = [dict(example_id=f"x{i:03d}", shared_prefix=txt(p), privileged=txt(priv), shared_mid=txt(mid), answer="", student_stub="", interleaved=None, question=txt(mid), answer_text="", kind="fact", target_lines=[0, 1],
             expected_answer_chars=VAL, rag_scope="window", corpus="toy", truth=txt(ans)) for i, (p, priv, mid, ans) in enumerate(items(48, 1000))]
open(HERE + "/examples.jsonl", "w", encoding="utf-8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)); print(len(rows), "items")
