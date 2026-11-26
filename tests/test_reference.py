import datetime as dt

from hr import hrdb, reference

D = dt.date


def test_law_examples():
    assert reference.annual_leave(D(2026, 3, 2), D(2026, 12, 1)) == 8      # 1년 미만, 8개월
    assert reference.annual_leave(D(2025, 12, 1), D(2026, 12, 1)) == 15    # 만 1년
    assert reference.annual_leave(D(2023, 12, 1), D(2026, 12, 1)) == 16    # 만 3년: 가산 시작
    assert reference.annual_leave(D(2023, 12, 2), D(2026, 12, 1)) == 15    # 하루 모자란 3년
    assert reference.annual_leave(D(1999, 1, 4), D(2026, 12, 1)) == 25     # 상한


def test_hr_seed_matches_law():
    # HR 시스템에 저장한 부여 일수가 법 계산과 같은지 (출근율 80% 미만인 E004는 개근 월 데이터가 없어 제외)
    for emp_id, _, _, hire, rate, granted, _, _ in hrdb.SEED:
        if rate >= 0.8:
            assert reference.annual_leave(D.fromisoformat(hire), hrdb.TODAY, rate) == granted, emp_id
