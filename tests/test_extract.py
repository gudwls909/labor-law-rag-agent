"""추출 결과의 코드 검증 (LLM, API 없음)"""
from hr import extract

CONV = {"id": "X", "channel": "#팀", "date": "2026-11-01", "messages": [
    {"id": "m1", "user": "A", "role": "플랫폼팀 사원", "text": "당일 아침에 말해도 될걸요?"},
    {"id": "m2", "user": "B", "role": "인사팀 담당자", "text": "재택근무는 전주 금요일까지 팀 캘린더에 등록해야 해요."}]}


def r(ev, src, status="확정"):
    return {"topic": "재택", "statement": "s", "kind": "규칙", "applies_to": "", "contact": "", "valid_from": None,
            "status": status, "source_messages": src, "evidence": ev}


def test_evidence_not_in_source_is_dropped():
    kept, dropped = extract.verify(CONV, [r("전날까지 신청", ["m2"])])
    assert not kept and dropped[0]["drop"]


def test_evidence_match_ignores_spaces():
    kept, _ = extract.verify(CONV, [r("전주금요일까지 팀캘린더에", ["m2"])])
    assert kept[0]["status"] == "확정"


def test_coworker_claim_is_downgraded():
    kept, _ = extract.verify(CONV, [r("당일 아침에 말해도", ["m1"])])
    assert kept[0]["status"] == "미확인"


def test_only_confirmed_rules_become_chunks():
    res = [{"conv": "X", "rules": [r("x", ["m2"]), r("y", ["m1"], "미확인")]}]
    ch = extract.to_chunks(res, [CONV])
    assert [c["id"] for c in ch] == ["예시전자 업무지식(대화) K001"]


def test_speaker_prefix_copied_into_evidence_is_ignored():
    kept, _ = extract.verify(CONV, [r("B (인사팀 담당자): 재택근무는 전주 금요일까지", ["m2"])])
    assert kept


def test_exception_stays_with_its_rule():
    res = [{"conv": "X", "rules": [r("x", ["m2"]), {**r("y", ["m2"]), "kind": "예외", "statement": "예외 s"}]}]
    ch = extract.to_chunks(res, [CONV])
    assert len(ch) == 1 and "예외 s" in ch[0]["text"]
