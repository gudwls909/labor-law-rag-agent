"""검색만 평가 (LLM 없음): 정답 인용 조문이 상위 k개 안에 들어오나. dev만 본다."""
import json
import sys

from dotenv import load_dotenv

sys.path.insert(0, ".")
load_dotenv()
from hr.retrieval import Retriever  # noqa: E402

items = [json.loads(l) for l in open("data/eval/dev.jsonl", encoding="utf-8")]
items = [i for i in items if i["citations"]]
for mode in ("bm25", "embed", "hybrid"):
    r = Retriever(mode)
    row = []
    for k in (1, 3, 5, 10):
        hit = 0
        for it in items:
            got = {c["id"] for c in r.search(it["question"], k)}
            hit += all(any(c in got for c in g) for g in it["citations"])
        row.append(f"@{k} {hit}/{len(items)}")
    print(f"{mode:7}", "  ".join(row))
    if mode == "hybrid":
        for it in items:
            got = [c["id"] for c in r.search(it["question"], 5)]
            if not all(any(c in got for c in g) for g in it["citations"]):
                print("   놓침", it["id"], it["question"][:30], "| 정답", it["citations"], "| 1위", got[0])
