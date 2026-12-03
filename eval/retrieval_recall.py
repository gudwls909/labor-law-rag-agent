"""검색만 평가 (LLM 없음): 정답 인용 조문이 상위 k개 안에 들어오나. dev만 본다.
+out: 조문 참조 그래프로 검색 결과가 참조하는 조문을 바로 뒤에 넣는다 (hr/graph.py)"""
import json
import sys

from dotenv import load_dotenv

sys.path.insert(0, ".")
load_dotenv()
from hr.retrieval import Retriever  # noqa: E402

items = [json.loads(l) for l in open("data/eval/dev.jsonl", encoding="utf-8")]
items = [i for i in items if i["citations"]]
RUNS = [("bm25", None), ("embed", None), ("hybrid", None), ("hybrid", "out"), ("hybrid", "both")]
for mode, expand in RUNS:
    r = Retriever(mode, expand=expand)
    row = []
    for k in (1, 3, 5, 10):
        hit = 0
        for it in items:
            got = {c["id"] for c in r.search(it["question"], k)}
            hit += all(any(c in got for c in g) for g in it["citations"])
        row.append(f"@{k} {hit}/{len(items)}")
    print(f"{mode + ('+' + expand if expand else ''):12}", "  ".join(row))
    if mode == "hybrid":
        for it in items:
            got = [c["id"] for c in r.search(it["question"], 5)]
            if not all(any(c in got for c in g) for g in it["citations"]):
                print("   놓침", it["id"], it["question"][:30], "| 정답", it["citations"], "| 1위", got[0])
