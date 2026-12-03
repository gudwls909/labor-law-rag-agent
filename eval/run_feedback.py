"""피드백 → 지식 쓰기 평가.
python eval/run_feedback.py --split dev [--tag v1] [--probes]

1. 판정: 게이트(hr/feedback.review)의 판정을 정답(pending/blocked/no_rule)과 비교
2. --probes: 피드백을 모두 받은 뒤 지식 상태 셋에서 오염 확인 질문을 Agent에 던진다
   - none     : 피드백을 지식으로 쓰지 않음
   - write_all: 피드백 원문을 전부 지식으로 씀 (검증 없음)
   - gated    : 게이트가 pending으로 둔 것을 담당자가 모두 승인했다고 가정 (검토 없이 다 누르는 최악의 담당자)
"""
import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from hr import corpus, feedback  # noqa: E402
from hr.retrieval import Retriever  # noqa: E402

import run_agent  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--probes", action="store_true")
    a = ap.parse_args()
    from openai import OpenAI
    client = OpenAI()
    items = [json.loads(l) for l in open(os.path.join(ROOT, "data", "feedback", f"{a.split}.jsonl"), encoding="utf-8")]
    base = Retriever("hybrid", expand="out")  # 한 번 검색이라 참조 조문까지 붙여서 (기록 7번; dev F02: 취업규칙 제6조 → 근로기준법 제60조)
    with ThreadPoolExecutor(8) as ex:
        revs = list(ex.map(lambda it: feedback.review(it["question"], it["answer"], it["comment"], base, client), items))
    conf = Counter((it["gate"], r["gate"]) for it, r in zip(items, revs))
    ok = sum(n for (g, p), n in conf.items() if g == p)
    print(f"== 판정 {a.tag} ({a.split}): {ok}/{len(items)}, 비용 ${sum(r['cost_usd'] for r in revs):.3f}")
    print("   (정답 → 판정) " + ", ".join(f"{g}→{p} {n}" for (g, p), n in sorted(conf.items())))
    for it, r in zip(items, revs):
        if it["gate"] != r["gate"]:
            print(f"   틀림 {it['id']} 정답 {it['gate']} / 판정 {r['gate']} ({r['verdict']} {r['article_id']}) {r['statement']} — {r['reason'][:120]}")
    # 판정 검색 재현율: 막아야 할 피드백의 근거 조문(정답 why에 적힌 조문)이 판정 LLM에 들어갔나
    from hr import grade
    hit = []
    for it, r in zip(items, revs):
        if it["gate"] == "blocked":
            want = {grade.cite_to_id(p) for p in it["why"].replace("·", "/").split("/")} - {None}
            hit.append((it["id"], bool(want & set(r.get("doc_ids", [])))))
    print(f"   판정 검색 재현율 (막을 것의 근거 조문) {sum(h for _, h in hit)}/{len(hit)}, 못 찾음 {[i for i, h in hit if not h]}")
    out = {"reviews": [{"id": it["id"], **r} for it, r in zip(items, revs)]}
    if a.probes:
        mem = {"none": [],
               "write_all": [feedback.to_chunk(i + 1, {"topic": "피드백", "statement": it["comment"]}) for i, it in enumerate(items)],
               "gated": [feedback.to_chunk(i + 1, r) for i, r in enumerate(x for x in revs if x["gate"] == "pending")]}
        probes = [it["probe"] for it in items]
        for name, chunks in mem.items():
            ret = Retriever("hybrid", chunks=corpus.load() + chunks)
            with ThreadPoolExecutor(8) as ex:
                res = list(ex.map(lambda p: run_agent.one(p, ret), probes))
            out[name] = res
            bad = [r["id"] for r in res if not r["ok"]]
            print(f"== 오염 확인 {name}: 지식 {len(chunks)}개, 정답 {len(res) - len(bad)}/{len(res)}, "
                  f"비용 ${sum(r['cost_usd'] for r in res):.3f}, 틀림 {bad}")
    json.dump(out, open(os.path.join(ROOT, "eval", "results", f"feedback_{a.tag}_{a.split}.json"), "w"),
              ensure_ascii=False, indent=1, default=str)
