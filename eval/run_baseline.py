"""베이스라인: LLM 한 번 호출 (도구 없음). mode = none(문서 없이) | bm25 | embed | hybrid (상위 k개 조문을 붙임)

python eval/run_baseline.py --mode bm25 --split dev
held-out은 모든 방법이 완성된 뒤 한 번만 돌린다.
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
load_dotenv(os.path.join(ROOT, ".env"))
from openai import OpenAI  # noqa: E402

from hr import grade, hrdb  # noqa: E402
from hr.retrieval import Retriever  # noqa: E402

MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")
PRICE = {"gpt-5-mini": (0.25, 2.00)}  # $/1M 토큰 (입력, 출력)

SYSTEM = f"""너는 예시전자 주식회사의 인사(HR) 담당 도우미다. 오늘은 {hrdb.TODAY.isoformat()}이다.
직원 질문에 한국어로 답하고, 근거가 된 법령·사내 규정 조문을 인용한다.
{{context_rule}}
답할 근거가 없으면 지어내지 말고 answerable을 false로 하고 "문서에 없다"고 답한다.
JSON으로만 답한다: {{{{"answer": "답변", "citations": ["법령명 제N조", ...], "answerable": true/false}}}}"""

RULE_DOCS = "아래 [문서]에 있는 내용만 근거로 삼는다. 인용은 [문서]의 조문 id를 그대로 쓴다."
RULE_NONE = "문서는 주어지지 않는다. 알고 있는 한국 노동법 지식으로 답한다. 예시전자 사내 규정은 알 수 없다."


def ask(client, retriever, item, k):
    user = f"(질문한 직원 사번: {item['user']})\n" if item["user"] else ""
    if retriever:
        docs = retriever.search(item["question"], k)
        ctx = "\n\n".join(f"[{c['id']}] {c['title']}\n{c['text']}" for c in docs)
        content = f"[문서]\n{ctx}\n\n[질문]\n{user}{item['question']}"
        sysmsg = SYSTEM.format(context_rule=RULE_DOCS)
    else:
        content, sysmsg = f"[질문]\n{user}{item['question']}", SYSTEM.format(context_rule=RULE_NONE)
    t0 = time.time()
    r = client.chat.completions.create(model=MODEL, response_format={"type": "json_object"},
                                       messages=[{"role": "system", "content": sysmsg}, {"role": "user", "content": content}])
    try:
        out = json.loads(r.choices[0].message.content)
    except json.JSONDecodeError:
        out = {"answer": r.choices[0].message.content, "citations": [], "answerable": True}
    g = grade.grade(item, out, requests=[])  # 베이스라인은 도구가 없어 휴가 신청을 만들 수 없다
    return {**g, "output": out, "tokens": (r.usage.prompt_tokens, r.usage.completion_tokens), "latency_s": round(time.time() - t0, 1)}


def summarize(results):
    by = defaultdict(list)
    for r in results:
        by[r["category"]].append(r)
    for cat, rs in sorted(by.items()):
        print(f"  {cat:17} 정답 {sum(r['ok'] for r in rs)}/{len(rs)}")
    cits = [r for r in results if r["citation_ok"] is not None]
    pin, pout = PRICE.get(MODEL, (0, 0))
    cost = sum(r["tokens"][0] * pin + r["tokens"][1] * pout for r in results) / 1e6
    print(f"  전체 정답 {sum(r['ok'] for r in results)}/{len(results)}, 답 문구 {sum(r['answer_ok'] for r in results)}/{len(results)}, "
          f"인용 {sum(r['citation_ok'] for r in cits)}/{len(cits)}, 지어낸 인용 {sum(r['fake_citations'] for r in results)}개, 비용 ${cost:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["none", "bm25", "embed", "hybrid"], required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--expand", default=None, help="out: 조문 참조 그래프로 검색 결과 확장")
    ap.add_argument("--tag", default="", help="반복 실행 구분 (예: r0)")
    ap.add_argument("--regrade", action="store_true", help="저장된 답을 LLM 호출 없이 다시 채점 (채점 기준을 고쳤을 때)")
    a = ap.parse_args()
    items = [json.loads(l) for l in open(os.path.join(ROOT, "data", "eval", f"{a.split}.jsonl"), encoding="utf-8")]
    path = os.path.join(ROOT, "eval", "results", f"baseline_{a.mode}_{a.split}{'_' + a.tag if a.tag else ''}.json")
    if a.regrade:
        old = {r["id"]: r for r in json.load(open(path))}
        results = [{**old[it["id"]], **grade.grade(it, old[it["id"]]["output"], requests=[])} for it in items]
        json.dump(results, open(path, "w"), ensure_ascii=False, indent=1)
        print(f"== {a.mode} ({a.split}, 다시 채점)")
        summarize(results)
        sys.exit()
    client = OpenAI()
    retriever = None if a.mode == "none" else Retriever(a.mode, client=client, expand=a.expand)
    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(lambda it: ask(client, retriever, it, a.k), items))
    os.makedirs(os.path.join(ROOT, "eval", "results"), exist_ok=True)
    json.dump(results, open(path, "w"), ensure_ascii=False, indent=1)
    print(f"== {a.mode} ({a.split}, k={a.k})")
    summarize(results)
