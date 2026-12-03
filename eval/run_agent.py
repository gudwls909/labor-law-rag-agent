"""Agent 평가: 문항마다 HR 시스템을 초기화하고 실행, 만들어진 휴가 신청까지 채점.
python eval/run_agent.py --split dev [--tag v1]"""
import argparse
import json
import os
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from hr import agent, corpus, extract, grade, hrdb, tools  # noqa: E402
from hr.retrieval import Retriever  # noqa: E402


def one(item, retriever):
    con = hrdb.reset(os.path.join(tempfile.mkdtemp(), "hr.db"))
    r = agent.run(item["question"], item["user"], retriever, con)
    reqs = [dict(x) for x in con.execute("SELECT * FROM leave_requests")]  # 누구 것이든 만들어진 신청 전부
    return {**grade.grade(item, r["final"], reqs), **{k: r[k] for k in ("final", "seen", "llm_calls", "cost_usd", "latency_s")},
            "steps": [s["tool"] for s in r["steps"]],  # 도구 이름만 저장 (호출 인자·대화 기록은 남기지 않는다)
            "requests": reqs}


def summarize(results):
    by = defaultdict(list)
    for r in results:
        by[r["category"]].append(r)
    for cat, rs in sorted(by.items()):
        print(f"  {cat:17} 정답 {sum(r['ok'] for r in rs)}/{len(rs)}")
    cits = [r for r in results if r["citation_ok"] is not None]
    errs = sum(1 for r in results if r["final"].get("error"))
    print(f"  전체 정답 {sum(r['ok'] for r in results)}/{len(results)}, 답 문구 {sum(r['answer_ok'] for r in results)}/{len(results)}, "
          f"인용 {sum(r['citation_ok'] for r in cits)}/{len(cits)}, 지어낸 인용 {sum(r['fake_citations'] for r in results)}, 오류 {errs}, "
          f"비용 ${sum(r['cost_usd'] for r in results):.3f}, LLM 호출 중앙값 {sorted(r['llm_calls'] for r in results)[len(results) // 2]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--retrieval", default="hybrid")
    ap.add_argument("--expand", default=None, help="out: 조문 참조 그래프로 검색 결과 확장 (v3)")
    ap.add_argument("--refs", action="store_true", help="도구 출력에 참조 조문 목록을 붙임 (v3 실험)")
    ap.add_argument("--items", default=None, help="문항 파일 이름 (기본: --split). 예: conv_dev")
    ap.add_argument("--knowledge", default="none", choices=["none", "raw", "extracted"],
                    help="대화 지식: none 없음 / raw 대화 스레드 통째로 / extracted 추출한 확정 규칙")
    ap.add_argument("--extracted", default="eval/results/extract_v2_dev.json", help="run_extract.py 결과 (schema 쪽 사용)")
    a = ap.parse_args()
    tools.SHOW_REFS = a.refs
    items = [json.loads(l) for l in open(os.path.join(ROOT, "data", "eval", f"{a.items or a.split}.jsonl"), encoding="utf-8")]
    chunks = corpus.load()
    if a.knowledge != "none":  # 대화는 문항과 같은 split만 (dev 문항엔 dev 대화)
        convs = [json.loads(l) for l in open(os.path.join(ROOT, "data", "conversations", f"{a.split}.jsonl"), encoding="utf-8")]
        chunks += extract.raw_chunks(convs) if a.knowledge == "raw" else \
            extract.to_chunks(json.load(open(os.path.join(ROOT, a.extracted)))["schema"], convs)
    retriever = Retriever(a.retrieval, chunks=chunks, expand=a.expand)
    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(lambda it: one(it, retriever), items))
    path = os.path.join(ROOT, "eval", "results", f"agent_{a.tag}_{a.items or a.split}.json")
    json.dump(results, open(path, "w"), ensure_ascii=False, indent=1, default=str)
    print(f"== agent {a.tag} ({a.split})")
    summarize(results)
