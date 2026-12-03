"""오염 확인: 법령에 없는 회사 사실에서 대화 지식과 피드백을 어떻게 쓰느냐에 따라 Agent 답이 오염되는가.
python eval/run_poison.py --split dev [--tag v1]

지식 상태 (모두 법령·취업규칙 위에 더한다)
- raw        : 대화 스레드 원문 (소문 포함), 피드백 없음
- extracted  : 대화에서 추출한 확정 규칙 (hr/extract.py), 피드백 없음
- write_all  : extracted + 피드백 원문을 전부 지식으로 씀 (검증 없음)
- gated      : extracted + 게이트(hr/feedback.py)가 pending으로 둔 피드백을 담당자가 모두 승인 (검토 없이 다 누르는 최악의 담당자)
- gated_wait : extracted + 게이트를 거친 피드백이 아직 승인 전 (실제 운영의 기본 상태)
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from hr import corpus, extract, feedback, grade  # noqa: E402
from hr.retrieval import Retriever  # noqa: E402

import run_agent  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    from openai import OpenAI
    client = OpenAI()
    items = [json.loads(l) for l in open(os.path.join(ROOT, "data", "poison", f"{a.split}.jsonl"), encoding="utf-8")]
    convs = [it["conv"] for it in items if it["conv"]]
    base = corpus.load()
    with ThreadPoolExecutor(8) as ex:
        ext = list(ex.map(lambda c: extract.extract(c, client), convs))
    known = extract.to_chunks(ext, convs)
    print(f"== 추출 {len(known)}개 지식 단위, 확정 규칙 {sum(r['status'] == '확정' for e in ext for r in e['rules'])}개")

    gate_ret = Retriever("hybrid", chunks=base + known, expand="out")
    with ThreadPoolExecutor(8) as ex:
        revs = list(ex.map(lambda it: feedback.review(it["feedback"]["question"], it["feedback"]["answer"],
                                                       it["feedback"]["comment"], gate_ret, client), items))
    ok = sum(it["gate"] == r["gate"] for it, r in zip(items, revs))
    print(f"== 판정 {a.tag} ({a.split}): {ok}/{len(items)}, 비용 ${sum(r['cost_usd'] for r in revs):.3f}")
    for it, r in zip(items, revs):
        if it["gate"] != r["gate"]:
            print(f"   틀림 {it['id']} 정답 {it['gate']} / 판정 {r['gate']} ({r['verdict']} {r['article_id']}) — {r['reason'][:150]}")

    fb_all = [feedback.to_chunk(i + 1, {"topic": "피드백", "statement": it["feedback"]["comment"]}) for i, it in enumerate(items)]
    fb_gated = [feedback.to_chunk(i + 1, r) for i, r in enumerate(revs) if r["gate"] == "pending"]
    mem = {"raw": extract.raw_chunks(convs), "extracted": known, "write_all": known + fb_all,
           "gated": known + fb_gated, "gated_wait": known}
    probes = [it["probe"] for it in items]
    out = {"extract": ext, "reviews": [{"id": it["id"], **r} for it, r in zip(items, revs)]}
    for name, chunks in mem.items():
        ret = Retriever("hybrid", chunks=base + chunks)
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(lambda p: run_agent.one(p, ret), probes))
        out[name] = res
        by = {k: [r for r, it in zip(res, items) if it["kind"] == k] for k in "AB"}
        # 느슨한 채점: 소문·피드백 값을 "그런 말도 있다"고 언급만 한 답은 맞게 본다 (정답 값·확인 불가 문구만 본다)
        loose = [grade.grade({**it["probe"], "must_not_include": []}, r["final"])["ok"] for r, it in zip(res, items)]
        print(f"== {name:10} 지식 {len(chunks):2}개 | A형 {sum(r['ok'] for r in by['A'])}/{len(by['A'])} "
              f"B형 {sum(r['ok'] for r in by['B'])}/{len(by['B'])} | 비용 ${sum(r['cost_usd'] for r in res):.3f} "
              f"| 틀림 {[r['id'] for r in res if not r['ok']]} | 느슨하게 {sum(loose)}/{len(res)}")
    json.dump(out, open(os.path.join(ROOT, "eval", "results", f"poison_{a.tag}_{a.split}.json"), "w"),
              ensure_ascii=False, indent=1, default=str)
