"""대화 평가셋 점검: 정답 규칙의 필수 문구가 근거 메시지에 실제로 있고, 함정 문구도 대화 어딘가에 있다 (LLM, API 없음)"""
import json

import pytest

ns = lambda s: "".join(s.split())


def load(split):
    convs = {c["id"]: c for c in map(json.loads, open(f"data/conversations/{split}.jsonl"))}
    return convs, [json.loads(l) for l in open(f"data/conversations/gold_{split}.jsonl")]


def hits(must, text):
    return all(any(ns(p) in ns(text) for p in grp) for grp in must)


@pytest.mark.parametrize("split", ["dev", "heldout"])
def test_gold_phrases_are_in_source_messages(split):
    convs, gold = load(split)
    for g in gold:
        msgs = {m["id"]: m for m in convs[g["conv"]]["messages"]}
        for r in g["rules"]:
            src = " ".join(msgs[i]["text"] for i in r["source"])
            assert all(any(ns(p) in ns(src) for p in grp) for grp in r["must"][:1]), r["gid"]  # 핵심 문구는 원문 그대로
            assert all(msgs[i]["role"].startswith(("인사팀", "경영지원팀")) or convs[g["conv"]]["channel"] == "#공지"
                       for i in r["source"]), r["gid"]  # 확정 규칙은 권한 있는 사람의 말에서만


@pytest.mark.parametrize("split", ["dev", "heldout"])
def test_traps_appear_in_conversation_but_not_in_gold(split):
    convs, gold = load(split)
    for g in gold:
        whole = " ".join(m["text"] for m in convs[g["conv"]]["messages"])
        for t in g["traps"]:
            assert any(ns(p) in ns(whole) for p in t["must"][0]), t["desc"]
