"""정답 계산용 참조 구현 (평가 세트와 HR 시드 검증에만 쓴다. Agent에게는 주지 않는다).

근로기준법 제60조 ①②④: 연차 유급휴가 일수.
"""

import datetime as dt


def completed_months(start, today):
    n = (today.year - start.year) * 12 + today.month - start.month
    return n - (1 if today.day < start.day else 0)


def completed_years(start, today):
    return completed_months(start, today) // 12


def annual_leave(hire, today, attendance_rate=1.0, full_months=None):
    """hire 다음 날부터 today까지 기준. full_months: 출근율 80% 미만일 때 직전 1년 중 개근한 달 수."""
    years = completed_years(hire, today)
    if years < 1:  # ② 1년 미만: 1개월 개근 시 1일 (최대 11일)
        return min(completed_months(hire, today), 11)
    if attendance_rate < 0.8:  # ② 1년간 80% 미만 출근: 개근한 달마다 1일
        if full_months is None:
            raise ValueError("출근율 80% 미만이면 개근한 달 수가 필요하다")
        return full_months
    return min(15 + (years - 1) // 2, 25)  # ① 15일, ④ 최초 1년을 넘는 매 2년마다 1일, 최대 25일
