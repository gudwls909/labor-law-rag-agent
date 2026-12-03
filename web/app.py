"""웹 서비스: 직원이 질문하면 Agent가 조문을 찾아 답하고, 진행 과정(도구 호출)을 실시간으로 보여준다.

uvicorn web.app:app --port 8000
- 로그인 대신 데모 직원(E001~E007)을 고른다. 고른 직원 본인의 정보만 Agent가 볼 수 있다 (hr/tools.py).
- 공개 배포를 염두에 둔 비용 상한: 하루 전체 예산과 IP당 질문 수.
"""

import datetime as dt
import json
import os
import queue
import threading
from collections import defaultdict

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from hr import agent, corpus, grade, hrdb
from hr.retrieval import Retriever

DAILY_BUDGET_USD = float(os.getenv("DAILY_BUDGET_USD", "2.0"))
PER_IP_DAILY = int(os.getenv("PER_IP_DAILY", "30"))
HERE = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(title="HR 문서 Agent")
ARTICLES = {c["id"]: c for c in corpus.load()}
retriever = Retriever("hybrid")  # 그래프 확장은 Agent에서 이득이 없어 쓰지 않음 (기록 7번)
if not os.path.exists(hrdb.DB_PATH):
    hrdb.reset()

# shortcut: 사용량을 프로세스 메모리에 둔다 → 재시작하면 초기화되고 워커가 여럿이면 따로 센다. 여러 워커로 늘리면 DB로
_usage = {"day": None, "spent": 0.0, "ips": defaultdict(int)}
_lock = threading.Lock()


def _admit(ip):
    """오늘 예산과 IP 한도를 확인하고 질문 1건을 센다. 거부 사유를 돌려준다(통과면 None)."""
    with _lock:
        today = dt.date.today()
        if _usage["day"] != today:
            _usage.update(day=today, spent=0.0, ips=defaultdict(int))
        if _usage["spent"] >= DAILY_BUDGET_USD:
            return "오늘 데모 사용량(비용 상한)을 다 썼습니다. 내일 다시 시도해 주세요."
        if _usage["ips"][ip] >= PER_IP_DAILY:
            return f"한 사용자당 하루 {PER_IP_DAILY}개까지 질문할 수 있습니다."
        _usage["ips"][ip] += 1
        return None


def _spend(usd):
    with _lock:
        _usage["spent"] += usd


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    user_id: str | None = None


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "index.html"))


@app.get("/api/employees")
def employees():
    con = hrdb.connect()
    return [dict(r) for r in con.execute("SELECT emp_id, name, team, status FROM employees ORDER BY emp_id")]


@app.get("/api/me/{emp_id}")
def me(emp_id: str):
    con = hrdb.connect()
    _daily_clear(con)
    e = hrdb.get_employee(con, emp_id)
    if "error" in e:
        raise HTTPException(404, e["error"])
    return {"employee": e, "leave_requests": hrdb.list_leave_requests(con, emp_id)}


@app.get("/api/article")
def article(id: str):
    c = ARTICLES.get(id) or ARTICLES.get(grade.cite_to_id(id) or "")
    if c is None:
        raise HTTPException(404, "없는 조문")
    return c


_cleared_day = None


def _daily_clear(con):
    """방문자들이 만든 데모 휴가 신청을 하루에 한 번 지운다 (누구나 누르는 초기화 버튼 대신).
    직원 정보는 신청으로 바뀌지 않으니 신청 내역만 지우면 시드 상태로 돌아간다."""
    global _cleared_day
    with _lock:
        if _cleared_day != dt.date.today():
            con.execute("DELETE FROM leave_requests")
            con.commit()
            _cleared_day = dt.date.today()


@app.post("/api/ask")
def ask(body: Ask, request: Request):
    con = hrdb.connect()
    _daily_clear(con)
    if body.user_id and "error" in hrdb.get_employee(con, body.user_id):
        raise HTTPException(400, "없는 사번")
    reason = _admit(request.client.host if request.client else "?")
    if reason:
        raise HTTPException(429, reason)

    events = queue.Queue()

    def work():
        try:
            r = agent.run(body.question, body.user_id, retriever, con,
                          on_step=lambda name, args: events.put({"type": "step", "tool": name,  # 제출 내용은 final로 따로 간다
                                                                 "args": {} if name == "submit_answer" else args}))
            _spend(r["cost_usd"])
            f = r["final"]
            cites = [{"text": c, "id": grade.cite_to_id(c)} for c in f.get("citations") or []]
            events.put({"type": "final", "answer": f.get("answer", ""), "answerable": f.get("answerable", True),
                        "citations": cites, "error": f.get("error"), "cost_usd": r["cost_usd"], "latency_s": r["latency_s"]})
        except Exception as e:  # 스트림이 끊기지 않게 오류도 이벤트로 보낸다
            events.put({"type": "final", "answer": "", "citations": [], "error": f"{type(e).__name__}: {e}"[:300]})
        finally:
            events.put(None)

    threading.Thread(target=work, daemon=True).start()

    def stream():
        while (ev := events.get()) is not None:
            yield json.dumps(ev, ensure_ascii=False) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")
