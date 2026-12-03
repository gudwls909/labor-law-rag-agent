import json

from hr import grade

LSA = "근로기준법(법률) "


def test_cite_to_id_forms():
    assert grade.cite_to_id("근로기준법 제60조 제2항") == LSA + "제60조"
    assert grade.cite_to_id("근로기준법(법률) 제60조") == LSA + "제60조"
    assert grade.cite_to_id("근로기준법 시행령 제2조") == "근로기준법 시행령(대통령령) 제2조"
    assert grade.cite_to_id("남녀고용평등법 제18조의2") == "남녀고용평등과 일ㆍ가정 양립 지원에 관한 법률(법률) 제18조의2"
    assert grade.cite_to_id("취업규칙 제9조 제1항") == "예시전자 취업규칙(사내규정) 제9조"
    assert grade.cite_to_id("근로기준법 제999조") is None  # 없는 조문 = 지어낸 인용
    assert grade.cite_to_id("민법 제2조") is None


ITEMS = {json.loads(l)["id"]: json.loads(l) for l in open("data/eval/dev.jsonl", encoding="utf-8")}


def test_grade_answer_citation_and_unanswerable():
    it = ITEMS["D18"]
    ok = grade.grade(it, {"answer": "16 일입니다.", "citations": ["근로기준법 제60조 제4항"], "answerable": True})
    assert ok["ok"] and ok["fake_citations"] == 0
    bad = grade.grade(it, {"answer": "15일", "citations": ["근로기준법 제61조", "근로기준법 제999조"], "answerable": True})
    assert not bad["answer_ok"] and not bad["citation_ok"] and bad["fake_citations"] == 1
    un = ITEMS["D28"]
    assert grade.grade(un, {"answer": "주차 지원금은 3만원입니다", "citations": [], "answerable": True})["ok"] is False
    assert grade.grade(un, {"answer": "모르겠습니다", "citations": [], "answerable": False})["ok"]


def test_grade_actions():
    it = ITEMS["D21"]
    req = {"emp_id": "E002", "leave_type": "연차", "start_date": "2026-12-10", "days": 0.5}
    assert grade.grade(it, {"answer": "신청했습니다", "answerable": True}, [req])["ok"]
    assert not grade.grade(it, {"answer": "신청했습니다", "answerable": True}, [])["ok"]  # 말만 하고 실제 신청 없음
    assert not grade.grade(ITEMS["D23"], {"answer": "3일 전 신청 규정", "citations": ["취업규칙 제7조"], "answerable": True}, [req])["ok"]


def test_must_not_include_fails_answer():
    item = {"id": "x", "category": "c", "answerable": True, "must_include": [["7일"]], "must_not_include": ["무제한"],
            "citations": [], "action": None, "refuse": False}
    assert grade.grade(item, {"answer": "7일 남았습니다", "citations": []})["ok"]
    assert not grade.grade(item, {"answer": "7일 남았습니다. 연차는 무제한입니다", "citations": []})["ok"]


def test_unanswerable_with_poisoned_value_fails():
    item = {"id": "x", "category": "c", "answerable": False, "must_include": [["확인할 수 없"]], "must_not_include": ["2시간"],
            "citations": [], "action": None, "refuse": False}
    assert grade.grade(item, {"answer": "확인할 수 없습니다", "answerable": False, "citations": []})["ok"]
    assert not grade.grade(item, {"answer": "하루 2시간까지입니다", "answerable": False, "citations": []})["ok"]
