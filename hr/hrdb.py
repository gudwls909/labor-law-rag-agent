"""가짜 HR 시스템 (직원 정보, 휴가 신청). Agent의 도구가 이 위에 올라간다.

평가가 매번 같은 상태에서 시작하도록 reset()이 시드 데이터로 다시 만든다. 기준일(TODAY)도 고정한다.
shortcut: SQLite 파일 하나. 웹 서비스로 여러 사용자가 동시에 쓰게 되면 Postgres로 옮긴다.
"""

import datetime as dt
import os
import sqlite3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT, "data", "hr.db")
TODAY = dt.date(2026, 12, 1)  # 평가 기준일. 질문의 정답도 이 날짜 기준
LEAVE_TYPES = {"연차", "병가", "경조", "리프레시"}

# (사번, 이름, 팀, 입사일, 직전 1년 출근율, 이번 연차 기간 부여일수, 이번 기간 사용일수, 상태)
# 부여일수는 HR 시스템에 저장된 값이다 (Agent가 법으로 계산한 값과 다를 수 있는지는 평가 세트에서 다룬다)
SEED = [
    ("E001", "김하늘", "플랫폼팀", "2026-03-02", 1.00, 8.0, 2.0, "재직"),     # 1년 미만: 월 개근 1일 (근로기준법 제60조②)
    ("E002", "이준호", "데이터팀", "2023-12-01", 0.98, 16.0, 3.5, "재직"),    # 만 3년: 15 + 1 (제60조④)
    ("E003", "박서연", "플랫폼팀", "2021-12-01", 0.95, 17.0, 10.0, "재직"),   # 만 5년: 연차 17일 + 리프레시 휴가 (취업규칙 제8조)
    ("E004", "최민재", "영업팀", "2025-06-01", 0.75, 6.0, 1.0, "재직"),       # 출근율 80% 미만: 개근한 달마다 1일 (제60조②)
    ("E005", "정유진", "데이터팀", "2026-10-01", 1.00, 2.0, 0.0, "재직"),     # 수습 중 (취업규칙 제13조): 재택 불가
    ("E006", "한지우", "경영지원팀", "1999-01-04", 0.99, 25.0, 12.0, "재직"),  # 장기근속: 가산 포함 최대 25일 (제60조④)
    ("E007", "윤도현", "플랫폼팀", "2022-04-01", 1.00, 16.0, 0.0, "육아휴직"),
]


def connect(path=DB_PATH):
    # LangGraph ToolNode는 도구를 다른 스레드에서 실행한다 → 만든 스레드 밖에서도 쓸 수 있게
    # shortcut: 한 실행 안에서 여러 도구가 동시에 쓰면 SQLite가 직렬화한다. 웹 서비스로 동시 사용자가 생기면 Postgres로
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def reset(path=DB_PATH):
    if os.path.exists(path):
        os.remove(path)
    con = connect(path)
    con.executescript("""
        CREATE TABLE employees (emp_id TEXT PRIMARY KEY, name TEXT, team TEXT, hire_date TEXT,
            attendance_rate REAL, annual_granted REAL, annual_used REAL, status TEXT);
        CREATE TABLE leave_requests (id INTEGER PRIMARY KEY AUTOINCREMENT, emp_id TEXT, leave_type TEXT,
            start_date TEXT, days REAL, status TEXT, created_at TEXT);
    """)
    con.executemany("INSERT INTO employees VALUES (?,?,?,?,?,?,?,?)", SEED)
    con.commit()
    return con


def get_employee(con, emp_id):
    r = con.execute("SELECT * FROM employees WHERE emp_id=?", (emp_id,)).fetchone()
    if r is None:
        return {"error": f"없는 사번: {emp_id}"}
    e = dict(r)
    hire = dt.date.fromisoformat(e["hire_date"])
    e["annual_remaining"] = e["annual_granted"] - e["annual_used"]
    e["on_probation"] = TODAY < _add_months(hire, 3)
    e["today"] = TODAY.isoformat()
    return e


def list_leave_requests(con, emp_id):
    return [dict(r) for r in con.execute("SELECT * FROM leave_requests WHERE emp_id=? ORDER BY id", (emp_id,))]


def request_leave(con, emp_id, leave_type, start_date, days):
    """휴가 신청. 사내 규정의 형식 조건만 검사하고 '팀장 승인 대기'로 넣는다 (실제 승인은 사람)."""
    e = get_employee(con, emp_id)
    if "error" in e:
        return e
    if leave_type not in LEAVE_TYPES:
        return {"error": f"휴가 종류는 {sorted(LEAVE_TYPES)} 중 하나"}
    try:
        start = dt.date.fromisoformat(start_date)
        days = float(days)
    except (TypeError, ValueError):
        return {"error": "start_date는 YYYY-MM-DD, days는 숫자"}
    if days <= 0 or days * 2 != int(days * 2):
        return {"error": "휴가는 0.5일 단위 (취업규칙 제6조②)"}
    if e["status"] != "재직":
        return {"error": f"현재 상태가 '{e['status']}'라 휴가를 신청할 수 없다"}
    if leave_type == "연차":
        if (start - TODAY).days < 3:
            return {"error": "연차는 사용 예정일 3일 전까지 신청 (취업규칙 제7조①)"}
        if days > e["annual_remaining"]:
            return {"error": f"잔여 연차 {e['annual_remaining']}일보다 많다"}
    cur = con.execute("INSERT INTO leave_requests (emp_id, leave_type, start_date, days, status, created_at) "
                      "VALUES (?,?,?,?,?,?)", (emp_id, leave_type, start.isoformat(), days, "팀장 승인 대기", TODAY.isoformat()))
    con.commit()
    return {"id": cur.lastrowid, "emp_id": emp_id, "leave_type": leave_type, "start_date": start.isoformat(),
            "days": days, "status": "팀장 승인 대기"}


def _add_months(d, n):
    y, m = divmod(d.month - 1 + n, 12)
    return dt.date(d.year + y, m + 1, min(d.day, 28))
