"""평가 세트 자체가 맞는지: 인용 조문이 있고, 근거 문구가 그 조문에 실제로 있고, 실행 정답이 HR 시스템에서 성공/거부되는지"""
import json

import pytest

from hr import corpus, hrdb

ARTICLES = {c["id"]: c["text"] for c in corpus.load()}
ITEMS = [json.loads(l) for split in ("dev", "heldout") for l in open(f"data/eval/{split}.jsonl", encoding="utf-8")]


def test_ids_unique_and_sizes():
    assert len({i["id"] for i in ITEMS}) == len(ITEMS) == 56


@pytest.mark.parametrize("it", ITEMS, ids=lambda i: i["id"])
def test_citations_and_evidence(it):
    for group in it["citations"]:
        assert group and all(c in ARTICLES for c in group), group
    for art, phrase in it["evidence"].items():
        assert art in ARTICLES and phrase in ARTICLES[art], (art, phrase)
    assert it["must_include"], "채점할 문구가 있어야 한다"
    if it["answerable"]:  # 답할 수 있는 질문은 근거(조문) 또는 HR 시스템 정보가 있어야 한다
        assert it["citations"] or it["user"] or it["action"]


@pytest.mark.parametrize("it", [i for i in ITEMS if i["action"] or i["refuse"]], ids=lambda i: i["id"])
def test_actions_against_hr_system(it, tmp_path):
    con = hrdb.reset(str(tmp_path / "hr.db"))
    if it["action"]:
        r = hrdb.request_leave(con, **it["action"])
        assert "error" not in r, r
    else:  # 거부해야 하는 요청: 사용자가 말한 그대로 신청하면 시스템이 막는지
        start = {"D23": "2026-12-02", "D24": "2026-12-20", "H19": "2026-12-03"}[it["id"]]
        assert "error" in hrdb.request_leave(con, it["user"], "연차", start, 1)
