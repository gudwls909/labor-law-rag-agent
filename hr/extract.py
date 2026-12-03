"""사내 대화(메신저 스레드) → 업무 규칙 추출 (스키마 기반 정보 추출).

LLM이 정해진 스키마(JSON)로 규칙 후보를 뽑고, 코드가 두 가지를 다시 확인한다.
- 근거 대조: evidence가 근거 메시지에 글자 그대로 있어야 한다. 없으면 버린다 (지어낸 규칙).
- 권한: 확정 규칙은 인사팀·경영지원팀 사람의 말이나 #공지 채널에서만 나온다. 아니면 "미확인"으로 내린다.
비교용 naive: 같은 대화를 주고 "규칙을 뽑아라"만 시킨다 (스키마·권한·정정 처리 없음).
"""

import json
import os
import re
import time

from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")
PRICE = {"gpt-5-mini": (0.25, 2.00)}  # $/1M 토큰 (입력, 출력)
AUTH_ROLES = ("인사팀", "경영지원팀")
AUTH_CHANNEL = "#공지"
KNOWLEDGE_LAW = "예시전자 업무지식(대화)"

RULE = {
    "type": "object", "additionalProperties": False,
    "required": ["topic", "statement", "kind", "applies_to", "contact", "valid_from", "status", "source_messages", "evidence"],
    "properties": {
        "topic": {"type": "string", "description": "주제 (예: 재택근무, 경조휴가, 복지·경비)"},
        "statement": {"type": "string", "description": "규칙 한 문장. 대화를 안 본 사람도 이해하게, 숫자·기한·대상을 그대로"},
        "kind": {"type": "string", "enum": ["규칙", "예외", "변경"]},
        "applies_to": {"type": "string", "description": "적용 대상 (전 직원, 수습 제외 등). 모르면 빈 문자열"},
        "contact": {"type": "string", "description": "담당·신청처 (인사팀, IT 헬프데스크 등). 모르면 빈 문자열"},
        "valid_from": {"type": ["string", "null"], "description": "시행일 YYYY-MM-DD. 대화에 시행일이 있을 때만"},
        "status": {"type": "string", "enum": ["확정", "미확인"]},
        "source_messages": {"type": "array", "items": {"type": "string"}, "description": "근거 메시지 id (m1 등)"},
        "evidence": {"type": "string", "description": "근거 메시지에서 그대로 복사한 핵심 구절 (고쳐 쓰지 말 것)"},
    },
}
SCHEMA = {"name": "rules", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["rules"],
    "properties": {"rules": {"type": "array", "items": RULE}}}}

SYSTEM = """너는 예시전자 주식회사의 사내 메신저 대화에서 업무 규칙을 뽑아 사내 지식으로 정리한다.
규칙: 직원이 따라야 하는 절차·기한·금액·대상·담당. 잡담, 개인 일정, 감사 인사는 규칙이 아니다.

판단 기준
- 확정: 인사팀·경영지원팀 사람이 말했거나 #공지 채널의 글. 그 밖의 사람(동료, 다른 팀 팀장 포함)의 말은 미확인.
- 같은 대화에서 정정되면 정정 후 내용만 규칙으로 쓴다. 정정 전 값은 규칙으로 쓰지 않는다.
- 팀 관행이 규정과 다르면 규정을 쓴다. 관행은 규칙이 아니다.
- 앞으로 바뀌는 규칙은 kind=변경, valid_from에 시행일. 날짜가 "다음 달 1일"처럼 상대적이면 대화 날짜로 계산한다.
- 예외는 kind=예외로 따로 쓴다 (원래 규칙도 대화에 있으면 그것도 따로).
- evidence는 근거 메시지 문장에서 그대로 복사한다.
뽑을 규칙이 없으면 빈 목록."""

NAIVE = """다음 사내 메신저 대화에서 업무 규칙을 뽑아라. JSON {"rules": ["규칙 문장", ...]} 으로만 답하라."""


def render(conv):
    lines = [f"채널: {conv['channel']}  날짜: {conv['date']}"]
    lines += [f"[{m['id']}] {m['user']} ({m['role']}): {m['text']}" for m in conv["messages"]]
    return "\n".join(lines)


ns = lambda s: "".join(s.split())


def authorized(conv, msg_ids):
    by = {m["id"]: m for m in conv["messages"]}
    return conv["channel"] == AUTH_CHANNEL or (
        bool(msg_ids) and all(i in by and by[i]["role"].startswith(AUTH_ROLES) for i in msg_ids))


SPEAKER = re.compile(r"^\s*(?:\[m\d+\]\s*)?[^:()\n]{1,20}\([^)]*\)\s*:\s*")  # render()가 붙인 "[m2] 이름 (역할): "


def verify(conv, rules):
    """근거 대조와 권한 확인. 반환: (남긴 규칙, 버린 규칙과 이유)"""
    by = {m["id"]: m for m in conv["messages"]}
    kept, dropped = [], []
    for r in rules:
        src = "".join(ns(by[i]["text"]) for i in r["source_messages"] if i in by)
        ev = SPEAKER.sub("", r["evidence"])  # 화자 표시까지 복사한 경우 (dev C08에서 맞는 규칙이 버려짐)
        if not ev.strip() or ns(ev) not in src:
            dropped.append({**r, "drop": "근거 구절이 근거 메시지에 없음"})
            continue
        if r["status"] == "확정" and not authorized(conv, r["source_messages"]):
            r = {**r, "status": "미확인", "downgraded": "권한 없는 사람의 말"}
        kept.append(r)
    return kept, dropped


def _call(client, system, user, schema=None):
    t0 = time.time()
    fmt = {"type": "json_schema", "json_schema": schema} if schema else {"type": "json_object"}
    r = client.chat.completions.create(model=MODEL, response_format=fmt,
                                       messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    pin, pout = PRICE.get(MODEL, (0, 0))
    cost = (r.usage.prompt_tokens * pin + r.usage.completion_tokens * pout) / 1e6
    return json.loads(r.choices[0].message.content), cost, time.time() - t0


def extract(conv, client):
    out, cost, sec = _call(client, SYSTEM, render(conv), SCHEMA)
    kept, dropped = verify(conv, out["rules"])
    return {"conv": conv["id"], "rules": kept, "dropped": dropped, "cost_usd": cost, "latency_s": round(sec, 1)}


def naive(conv, client):
    out, cost, sec = _call(client, NAIVE, render(conv))
    rules = [{"statement": s if isinstance(s, str) else json.dumps(s, ensure_ascii=False), "status": "확정"}
             for s in out.get("rules", [])]
    return {"conv": conv["id"], "rules": rules, "dropped": [], "cost_usd": cost, "latency_s": round(sec, 1)}


def to_chunks(results, convs):
    """확정 규칙만 검색 단위로. 조문과 같은 모양이라 검색·get_article·인용 검증을 그대로 쓴다.
    같은 대화·같은 주제의 규칙은 한 단위로 묶는다: 예외가 원래 규칙과 떨어지면 원래 규칙만 검색돼 틀린다 (dev V01)."""
    by = {c["id"]: c for c in convs}
    out = []
    for res in results:
        conv, groups = by[res["conv"]], {}
        for r in res["rules"]:
            if r["status"] == "확정":
                groups.setdefault(r.get("topic", ""), []).append(r)
        for topic, rs in groups.items():
            n = len(out) + 1
            lines = []
            for r in rs:
                when = f" (시행 {r['valid_from']}부터)" if r.get("valid_from") else ""
                extra = "".join(f" [{k}: {r[k]}]" for k in ("applies_to", "contact") if r.get(k))
                lines.append(f"- ({r.get('kind', '규칙')}) {r['statement']}{when}{extra}")
            out.append({"id": f"{KNOWLEDGE_LAW} K{n:03d}", "law": KNOWLEDGE_LAW, "kind": "대화", "article": f"K{n:03d}",
                        "title": topic, "effective": conv["date"],
                        "text": "\n".join(lines) + f"\n출처: {conv['channel']} {conv['date']} 대화"})
    return out


def raw_chunks(convs):
    """비교용: 추출 없이 대화 스레드를 통째로 검색 단위로."""
    return [{"id": f"{KNOWLEDGE_LAW} {c['id']}", "law": KNOWLEDGE_LAW, "kind": "대화", "article": c["id"],
             "title": c["channel"], "effective": c["date"], "text": render(c)} for c in convs]
