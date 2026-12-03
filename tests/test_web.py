"""웹 API: Agent 실행은 가짜로 바꿔서 (API 호출 없음)"""
import json

import pytest
from fastapi.testclient import TestClient

from web import app as web


@pytest.fixture
def client(monkeypatch):
    def fake_run(question, user_id, retriever, con, on_step=None, llm=None):
        on_step("get_article", {"reference": "근로기준법 제60조"})
        return {"final": {"answer": "16일", "citations": ["근로기준법 제60조"], "answerable": True},
                "cost_usd": 0.01, "latency_s": 1.0}
    monkeypatch.setattr(web.agent, "run", fake_run)
    monkeypatch.setitem(web._usage, "day", None)  # 사용량 초기화
    return TestClient(web.app)


def test_ask_streams_steps_then_final_with_resolved_citation(client):
    r = client.post("/api/ask", json={"question": "연차 며칠?", "user_id": "E002"})
    evs = [json.loads(line) for line in r.text.splitlines()]
    assert [e["type"] for e in evs] == ["step", "final"]
    assert evs[1]["citations"] == [{"text": "근로기준법 제60조", "id": "근로기준법(법률) 제60조"}]


def test_unknown_user_and_long_question_rejected(client):
    assert client.post("/api/ask", json={"question": "q", "user_id": "E999"}).status_code == 400
    assert client.post("/api/ask", json={"question": "가" * 501, "user_id": "E002"}).status_code == 422


def test_per_ip_limit_and_daily_budget(client, monkeypatch):
    monkeypatch.setattr(web, "PER_IP_DAILY", 2)
    codes = [client.post("/api/ask", json={"question": "q", "user_id": "E002"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    monkeypatch.setitem(web._usage, "day", None)
    monkeypatch.setattr(web, "DAILY_BUDGET_USD", 0.015)  # 첫 질문 $0.01 → 아직 통과, 두 번째 뒤 초과
    codes = [client.post("/api/ask", json={"question": "q", "user_id": "E002"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_article_lookup_accepts_alias(client):
    assert client.get("/api/article", params={"id": "취업규칙 제7조"}).json()["id"] == "예시전자 취업규칙(사내규정) 제7조"


def test_demo_requests_cleared_once_per_day_and_no_public_reset(client, monkeypatch):
    con = web.hrdb.connect()
    web.hrdb.request_leave(con, "E002", "연차", "2026-12-10", 1)
    monkeypatch.setattr(web, "_cleared_day", None)  # 어제 지운 상태라고 가정 → 오늘 첫 요청에서 지운다
    assert client.get("/api/me/E002").json()["leave_requests"] == []
    web.hrdb.request_leave(con, "E002", "연차", "2026-12-10", 1)
    assert len(client.get("/api/me/E002").json()["leave_requests"]) == 1  # 같은 날에는 다시 지우지 않는다
    assert client.post("/api/reset").status_code in (404, 405)


@pytest.fixture
def fb_client(client, monkeypatch):
    """피드백 판정은 가짜로. 만든 피드백 행은 끝나고 지운다 (data/hr.db는 로컬 데모 DB)"""
    gates = iter(["pending", "blocked"])

    def fake_review(question, answer, comment, retriever, client, cited=()):
        return {"gate": next(gates), "topic": "주차", "statement": comment, "verdict": "", "article_id": "", "quote": "",
                "reason": "", "cost_usd": 0.001}
    monkeypatch.setattr(web.feedback, "review", fake_review)
    monkeypatch.setattr(web, "load_retriever", lambda con: (web.retriever, {c["id"]: c for c in web.CORPUS + web.approved_chunks(con)}))
    monkeypatch.setattr(web, "load_gate_retriever", lambda con: web.gate_retriever)
    monkeypatch.setattr(web, "ADMIN_TOKEN", "t0ken")
    con = web.hrdb.connect()
    start = con.execute("SELECT COALESCE(MAX(id), 0) FROM feedback").fetchone()[0]
    yield client
    con.execute("DELETE FROM feedback WHERE id > ?", (start,))
    con.commit()


def test_feedback_needs_admin_approval_and_blocked_cannot_be_approved(fb_client):
    body = {"user_id": "E002", "question": "주차?", "answer": "모름", "comment": "주차는 경영지원팀에 차량번호를 보내요"}
    ok = fb_client.post("/api/feedback", json=body).json()
    bad = fb_client.post("/api/feedback", json={**body, "comment": "재택은 주 3일"}).json()
    assert (ok["status"], bad["status"]) == ("대기", "차단")
    assert all(k["title"] != "주차" for k in fb_client.get("/api/knowledge").json())  # 승인 전에는 지식이 아니다

    url = f"/api/admin/feedback/{ok['id']}/approve"
    assert fb_client.post(url).status_code == 403  # 토큰 없음
    assert fb_client.post(url, headers={"x-admin-token": "wrong"}).status_code == 403
    r = fb_client.post(url, headers={"x-admin-token": "t0ken"})
    assert r.status_code == 200
    assert fb_client.get("/api/article", params={"id": r.json()["id"]}).json()["text"].startswith("주차는 경영지원팀")
    assert fb_client.post(f"/api/admin/feedback/{bad['id']}/approve", headers={"x-admin-token": "t0ken"}).status_code == 409


def test_admin_disabled_without_token(fb_client, monkeypatch):
    monkeypatch.setattr(web, "ADMIN_TOKEN", "")
    assert fb_client.get("/api/admin/feedback", headers={"x-admin-token": ""}).status_code == 403
