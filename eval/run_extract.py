"""대화 → 규칙 추출 채점: 스키마 기반(+근거 대조·권한) vs naive.
python eval/run_extract.py --split dev [--tag v1]

- 재현율: 정답 규칙 중 확정 규칙으로 뽑힌 비율 (필수 문구 묶음이 규칙 문장에 다 있으면 일치, 띄어쓰기 무시)
- 정밀도: 확정 규칙 중 정답 규칙과 일치하는 비율. 일치하지 않는 규칙은 목록으로 출력 → 정답에 빠진 규칙인지 사람이 본다
- 함정 위반: 함정(동료 추측, 정정 전 값, 어긋난 관행)과 일치하고 정답과는 일치하지 않는 확정 규칙
- 시행일: 시행일이 있는 정답 규칙 중 valid_from이 맞은 비율
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from hr import extract  # noqa: E402

ns = extract.ns


def hits(must, text):
    return all(any(ns(p) in ns(text) for p in grp) for grp in must)


def rule_text(r):
    return " ".join(str(r.get(k) or "") for k in ("statement", "applies_to", "contact"))


def score(results, gold):
    G = {g["conv"]: g for g in gold}
    tot = {"gold": 0, "found": 0, "confirmed": 0, "correct": 0, "trap": 0, "vf_n": 0, "vf_ok": 0,
           "dropped": 0, "downgraded": 0, "cost": 0.0}
    misses, extras, traps = [], [], []
    for res in results:
        g = G[res["conv"]]
        conf = [r for r in res["rules"] if r["status"] == "확정"]
        tot["confirmed"] += len(conf)
        tot["dropped"] += len(res["dropped"])
        tot["downgraded"] += sum(1 for r in res["rules"] if r.get("downgraded"))
        tot["cost"] += res["cost_usd"]
        for gr in g["rules"]:
            tot["gold"] += 1
            m = [r for r in conf if hits(gr["must"], rule_text(r))]
            if m:
                tot["found"] += 1
            else:
                misses.append((gr["gid"], gr["must"]))
            if gr["valid_from"]:
                tot["vf_n"] += 1
                tot["vf_ok"] += any(r.get("valid_from") == gr["valid_from"] for r in m)
        for r in conf:
            ok = any(hits(gr["must"], rule_text(r)) for gr in g["rules"])
            tot["correct"] += ok
            if not ok:
                bad = [t["desc"] for t in g["traps"] if hits(t["must"], rule_text(r))]
                tot["trap"] += bool(bad)
                (traps if bad else extras).append((res["conv"], r["statement"], bad))
    return tot, misses, extras, traps


def report(name, tot, misses, extras, traps):
    p = tot["correct"] / max(1, tot["confirmed"])
    print(f"== {name}: 재현율 {tot['found']}/{tot['gold']}, 정밀도 {tot['correct']}/{tot['confirmed']} ({p:.0%}), "
          f"함정 위반 {tot['trap']}, 시행일 {tot['vf_ok']}/{tot['vf_n']}, 근거 없어 버림 {tot['dropped']}, "
          f"미확인으로 내림 {tot['downgraded']}, 비용 ${tot['cost']:.3f}")
    for gid, must in misses:
        print(f"   놓침 {gid} {must}")
    for c, s, bad in traps:
        print(f"   함정 {c} {bad[0]} ← {s}")
    for c, s, _ in extras:
        print(f"   정답 밖 {c} {s}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    from openai import OpenAI
    client = OpenAI()
    convs = [json.loads(l) for l in open(os.path.join(ROOT, "data", "conversations", f"{a.split}.jsonl"), encoding="utf-8")]
    gold = [json.loads(l) for l in open(os.path.join(ROOT, "data", "conversations", f"gold_{a.split}.jsonl"), encoding="utf-8")]
    out = {}
    for name, fn in (("schema", extract.extract), ("naive", extract.naive)):
        with ThreadPoolExecutor(8) as ex:
            out[name] = list(ex.map(lambda c: fn(c, client), convs))
        report(name, *score(out[name], gold))
    os.makedirs(os.path.join(ROOT, "eval", "results"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "eval", "results", f"extract_{a.tag}_{a.split}.json"), "w"),
              ensure_ascii=False, indent=1)
