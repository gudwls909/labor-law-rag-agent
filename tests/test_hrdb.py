import pytest

from hr import hrdb


@pytest.fixture
def con(tmp_path):
    return hrdb.reset(str(tmp_path / "hr.db"))


def test_employee_and_probation(con):
    e = hrdb.get_employee(con, "E005")
    assert e["on_probation"] and e["annual_remaining"] == 2.0
    assert not hrdb.get_employee(con, "E002")["on_probation"]
    assert "error" in hrdb.get_employee(con, "E999")


def test_request_leave_rules(con):
    assert "0.5일" in hrdb.request_leave(con, "E002", "연차", "2026-12-10", 0.3)["error"]
    assert "3일 전" in hrdb.request_leave(con, "E002", "연차", "2026-12-02", 1)["error"]
    assert "잔여" in hrdb.request_leave(con, "E002", "연차", "2026-12-10", 13)["error"]
    assert "육아휴직" in hrdb.request_leave(con, "E007", "연차", "2026-12-10", 1)["error"]
    assert "종류" in hrdb.request_leave(con, "E002", "휴식", "2026-12-10", 1)["error"]
    r = hrdb.request_leave(con, "E002", "연차", "2026-12-10", 0.5)
    assert r["status"] == "팀장 승인 대기"
    assert [x["days"] for x in hrdb.list_leave_requests(con, "E002")] == [0.5]


def test_reset_is_clean(tmp_path):
    p = str(tmp_path / "hr.db")
    con = hrdb.reset(p)
    hrdb.request_leave(con, "E002", "연차", "2026-12-10", 1)
    con.close()
    assert hrdb.list_leave_requests(hrdb.reset(p), "E002") == []  # 평가마다 같은 상태에서 시작
