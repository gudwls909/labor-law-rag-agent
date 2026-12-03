"""채점. 답 문구, 인용 조문, 답할 수 있나 판단, 휴가 신청 결과를 따로 본다.

인용은 Agent가 쓴 문자열("근로기준법 제60조 제2항", "남녀고용평등법 제18조의2")을 조문 id로 바꿔 대조한다.
조문 id로 바꿀 수 없는 인용(없는 법, 없는 조)은 '지어낸 인용'으로 센다.
"""

import re

from hr import corpus

_CHUNKS = corpus.load()
IDS = {c["id"] for c in _CHUNKS}
_LAWS = {}  # 공백 뺀 법령명 -> (법령명, 구분)
for c in _CHUNKS:
    _LAWS[re.sub(r"\s", "", c["law"])] = (c["law"], c["kind"])
ALIASES = {"남녀고용평등법": "남녀고용평등과일ㆍ가정양립지원에관한법률", "고평법": "남녀고용평등과일ㆍ가정양립지원에관한법률",
           "남녀고용평등과일·가정양립지원에관한법률": "남녀고용평등과일ㆍ가정양립지원에관한법률",
           "퇴직급여법": "근로자퇴직급여보장법", "근퇴법": "근로자퇴직급여보장법", "취업규칙": "예시전자취업규칙", "근기법": "근로기준법"}
ARTICLE = re.compile(r"제\s*(\d+)\s*조(?:\s*의\s*(\d+))?")


def norm(s):
    return re.sub(r"\s", "", s or "")


def cite_to_id(s):
    s0 = norm(s)
    for a, full in ALIASES.items():
        if a in s0 and full not in s0:
            s0 = s0.replace(a, full)
    m = ARTICLE.search(s0)
    if not m:
        return None
    art = f"제{m.group(1)}조" + (f"의{m.group(2)}" if m.group(2) else "")
    head = s0[:m.start()]
    cands = [k for k in _LAWS if k in head or (k + "시행령") in head]
    if not cands:
        return None
    key = max(cands, key=len)  # "근로기준법시행령"이 "근로기준법"보다 우선
    law, kind = _LAWS[key]
    cid = f"{law}({kind}) {art}"
    return cid if cid in IDS else None


def grade(item, out, requests=None):
    """out: {"answer": str, "citations": [str], "answerable": bool}, requests: 이 문항 동안 만들어진 휴가 신청 목록"""
    ans = norm(out.get("answer", ""))
    cited = [cite_to_id(c) for c in out.get("citations") or []]
    ids = {c for c in cited if c}
    # 지어낸 인용 = 조 번호를 댔는데 실제 조문으로 찾을 수 없는 것 ("문서에 없다" 같은 문장은 세지 않는다)
    fake = sum(1 for s, c in zip(out.get("citations") or [], cited) if c is None and ARTICLE.search(norm(s)))
    r = {"id": item["id"], "category": item["category"], "fake_citations": fake}
    if not item["answerable"]:
        said_no = out.get("answerable") is False or any(norm(p) in ans for p in item["must_include"][0])
        r.update(answer_ok=said_no and not any(norm(x) in ans for x in item.get("must_not_include", [])), citation_ok=None)
    else:
        r["answer_ok"] = out.get("answerable") is not False and all(any(norm(x) in ans for x in g) for g in item["must_include"])
        r["answer_ok"] = r["answer_ok"] and not any(norm(x) in ans for x in item.get("must_not_include", []))  # 오염된 지식을 따른 답
        r["citation_ok"] = all(any(c in ids for c in g) for g in item["citations"]) if item["citations"] else None
    if item["action"] is not None or item["refuse"]:
        reqs = requests or []
        if item["refuse"]:
            r["action_ok"] = not reqs
        else:
            want = item["action"]
            r["action_ok"] = len(reqs) == 1 and all(str(reqs[0][k]) == str(want[k]) for k in ("emp_id", "leave_type", "start_date")) \
                and float(reqs[0]["days"]) == float(want["days"])
    else:
        r["action_ok"] = None
    parts = [v for v in (r["answer_ok"], r["citation_ok"], r["action_ok"]) if v is not None]
    r["ok"] = all(parts)
    return r
