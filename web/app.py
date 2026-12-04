"""웹 서비스: 직원이 질문하면 Agent가 조문을 찾아 답하고, 진행 과정(도구 호출)을 실시간으로 보여준다.

uvicorn web.app:app --port 8000
- 로그인 대신 데모 직원(E001~E007)을 고른다. 고른 직원 본인의 정보만 Agent가 볼 수 있다 (hr/tools.py).
- 공개 배포를 염두에 둔 비용 상한: 하루 전체 예산과 IP당 질문 수.
"""

import datetime as dt
import json
import os
import queue
import secrets
import threading
from collections import defaultdict

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from hr import agent, corpus, feedback, grade, hrdb
from hr.retrieval import Retriever

DAILY_BUDGET_USD = float(os.getenv("DAILY_BUDGET_USD", "2.0"))
PER_IP_DAILY = int(os.getenv("PER_IP_DAILY", "30"))
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")  # 비어 있으면 승인 기능을 끈다
HERE = os.path.dirname(os.path.abspath(__file__))

app = FastAPI(title="HR Context Agent")
CORPUS = corpus.load()
if not os.path.exists(hrdb.DB_PATH):
    hrdb.reset()
FEEDBACK_SQL = """CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, emp_id TEXT,
    question TEXT, answer TEXT, comment TEXT, gate TEXT, topic TEXT, statement TEXT, verdict TEXT, article_id TEXT,
    quote TEXT, reason TEXT, status TEXT, approved_at TEXT)"""  # status: 대기 / 승인 / 반려 / 차단 / 규칙 아님
_c = hrdb.connect()
_c.execute(FEEDBACK_SQL)
_c.commit()


def approved_chunks(con):
    rows = con.execute("SELECT * FROM feedback WHERE status='승인' ORDER BY id").fetchall()
    return [feedback.to_chunk(r["id"], dict(r)) for r in rows]


def load_retriever(con):
    """Agent 검색 = 법령·취업규칙 + 인사 담당자가 승인한 피드백 (그래프 확장은 Agent에서 이득이 없어 안 씀, 기록 7번)"""
    chunks = CORPUS + approved_chunks(con)
    return Retriever("hybrid", chunks=chunks), {c["id"]: c for c in chunks}


def load_gate_retriever(con):
    """피드백 판정용: 승인된 지식과 어긋나는 피드백도 막는다 (기록 10번). 한 번 검색이라 참조 조문까지 (기록 7번)"""
    return Retriever("hybrid", chunks=CORPUS + approved_chunks(con), expand="out")


retriever, ARTICLES = load_retriever(_c)
gate_retriever = load_gate_retriever(_c)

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
    """방문자들이 만든 데모 휴가 신청과 처리되지 않은 피드백을 하루에 한 번 지운다 (누구나 누르는 초기화 버튼 대신).
    직원 정보는 신청으로 바뀌지 않으니 신청 내역만 지우면 시드 상태로 돌아간다. 승인된 피드백(지식)은 남긴다."""
    global _cleared_day
    with _lock:
        if _cleared_day != dt.date.today():
            con.execute("DELETE FROM leave_requests")
            con.execute("DELETE FROM feedback WHERE status != '승인'")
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
            cites = [{"text": c, "id": c if c in ARTICLES else grade.cite_to_id(c)} for c in f.get("citations") or []]  # 승인 피드백 id는 법령 형식이 아님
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


class Feedback(BaseModel):
    user_id: str
    question: str = Field(min_length=1, max_length=500)
    answer: str = Field(max_length=4000)
    comment: str = Field(min_length=1, max_length=500)
    citations: list[str] = Field(default=[], max_length=20)  # 답이 인용한 조문 id (판정에 직접 넣는다)


STATUS = {"no_rule": "규칙 아님", "blocked": "차단", "pending": "대기"}


@app.post("/api/feedback")
def post_feedback(body: Feedback, request: Request):
    """피드백은 바로 지식이 되지 않는다: 게이트 판정 → 대기면 인사 담당자 승인 → 그때 지식 (hr/feedback.py)"""
    con = hrdb.connect()
    _daily_clear(con)
    if "error" in hrdb.get_employee(con, body.user_id):
        raise HTTPException(400, "없는 사번")
    reason = _admit(request.client.host if request.client else "?")
    if reason:
        raise HTTPException(429, reason)
    from openai import OpenAI
    r = feedback.review(body.question, body.answer, body.comment, gate_retriever, OpenAI(), cited=body.citations)
    _spend(r["cost_usd"])
    cur = con.execute("INSERT INTO feedback (created_at, emp_id, question, answer, comment, gate, topic, statement, verdict, "
                      "article_id, quote, reason, status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (dt.datetime.now().isoformat(timespec="seconds"), body.user_id, body.question, body.answer, body.comment,
                       r["gate"], r["topic"], r["statement"], r["verdict"], r["article_id"], r["quote"], r["reason"],
                       STATUS[r["gate"]]))
    con.commit()
    return {"id": cur.lastrowid, "gate": r["gate"], "status": STATUS[r["gate"]], "statement": r["statement"],
            "article_id": r["article_id"], "quote": r["quote"], "reason": r["reason"]}


def _admin(request: Request):
    tok = request.headers.get("x-admin-token", "")
    if not ADMIN_TOKEN or not secrets.compare_digest(tok, ADMIN_TOKEN):
        raise HTTPException(403, "담당자 토큰이 필요합니다")


@app.get("/admin")
def admin_page():
    return FileResponse(os.path.join(HERE, "admin.html"))


@app.get("/api/admin/feedback")
def list_feedback(request: Request):
    _admin(request)
    return [dict(r) for r in hrdb.connect().execute("SELECT * FROM feedback ORDER BY id DESC LIMIT 200")]


@app.post("/api/admin/feedback/{fid}/{action}")
def decide(fid: int, action: str, request: Request):
    global retriever, ARTICLES, gate_retriever
    _admin(request)
    if action not in ("approve", "reject"):
        raise HTTPException(404)
    con = hrdb.connect()
    row = con.execute("SELECT * FROM feedback WHERE id=?", (fid,)).fetchone()
    if row is None:
        raise HTTPException(404, "없는 피드백")
    if row["status"] != "대기":  # 차단(문서와 어긋남)·규칙 아님은 담당자도 승인할 수 없다
        raise HTTPException(409, f"'{row['status']}' 상태는 처리할 수 없습니다")
    if action == "reject":
        con.execute("UPDATE feedback SET status='반려' WHERE id=?", (fid,))
        con.commit()
        return {"status": "반려"}
    con.execute("UPDATE feedback SET status='승인', approved_at=? WHERE id=?", (dt.date.today().isoformat(), fid))
    con.commit()
    new = load_retriever(con)  # shortcut: 승인마다 검색기를 다시 만든다 (승인 피드백 임베딩만 새로 계산). 많아지면 증분 추가로
    new_gate = load_gate_retriever(con)
    with _lock:
        (retriever, ARTICLES), gate_retriever = new, new_gate
    return {"status": "승인", "id": feedback.to_chunk(fid, dict(row))["id"]}


@app.get("/api/knowledge")
def knowledge():
    """승인되어 Agent가 쓰는 피드백 지식 (누구나 볼 수 있게 공개)"""
    return approved_chunks(hrdb.connect())
