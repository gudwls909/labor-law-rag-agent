"""반복 실행 결과 정리: 방법별 정답률(반복 평균), 범주별, Agent vs 베이스라인 문항별 짝 비교(문항 단위 bootstrap 95% CI).
python eval/summarize.py heldout"""
import glob
import json
import os
import random
import statistics
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
split = sys.argv[1] if len(sys.argv) > 1 else "heldout"
METHODS = {"문서 없음": f"baseline_none_{split}_r*.json", "키워드": f"baseline_bm25_{split}_r*.json",
           "임베딩": f"baseline_embed_{split}_r*.json", "둘 다": f"baseline_hybrid_{split}_r*.json",
           "Agent": f"agent_v2_r*_{split}.json"}

runs = {m: [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, "eval", "results", p)))] for m, p in METHODS.items()}
runs = {m: rs for m, rs in runs.items() if rs}
item_rate = {m: defaultdict(list) for m in runs}  # 방법 -> 문항 -> [반복별 정답]
cats = {}
for m, rs in runs.items():
    for res in rs:
        for r in res:
            item_rate[m][r["id"]].append(r["ok"])
            cats[r["id"]] = r["category"]

print(f"[{split}] 정답 수 (반복별) / 평균")
for m, rs in runs.items():
    per = [sum(r["ok"] for r in res) for res in rs]
    cost = statistics.mean(sum(r.get("cost_usd", 0) or 0 for r in res) for res in rs)
    cit = [r for res in rs for r in res if r["citation_ok"] is not None]
    print(f"  {m:6} {per}  평균 {statistics.mean(per):.1f}/{len(rs[0])}  인용 {sum(r['citation_ok'] for r in cit) / len(rs):.1f}/{len(cit) // len(rs)}"
          f"  지어낸 인용 {sum(r['fake_citations'] for res in rs for r in res)}" + (f"  비용/회 ${cost:.3f}" if m == "Agent" else ""))

print("\n범주별 (반복 평균 정답 수)")
allcats = sorted(set(cats.values()))
print("  " + " " * 17 + "".join(f"{m:>8}" for m in runs))
for c in allcats:
    ids = [i for i, cc in cats.items() if cc == c]
    print(f"  {c:17}" + "".join(f"{sum(statistics.mean(item_rate[m][i]) for i in ids):>6.1f}/{len(ids)}" for m in runs))

if "Agent" in runs:
    ids = sorted(cats)
    for base in [m for m in runs if m != "Agent"]:
        diff = [statistics.mean(item_rate["Agent"][i]) - statistics.mean(item_rate[base][i]) for i in ids]
        rng = random.Random(0)
        boots = sorted(statistics.mean(rng.choice(diff) for _ in diff) for _ in range(10000))
        print(f"\nAgent − {base}: 문항당 정답률 차이 평균 {statistics.mean(diff):+.3f}, 95% CI [{boots[250]:+.3f}, {boots[9750]:+.3f}]"
              f"  (Agent가 나음 {sum(d > 0 for d in diff)}, 같음 {sum(d == 0 for d in diff)}, 못함 {sum(d < 0 for d in diff)})")
