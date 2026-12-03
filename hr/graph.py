"""조문 참조 그래프: 조문 본문의 "제N조" 참조를 간선으로 뽑는다 (규칙 기반, LLM 없음).

참조 모양 (data/corpus.jsonl 조사):
- 「근로기준법」 제60조      → 이름이 적힌 법
- 법 제18조 (시행령 안)      → 모법          - 이 영 제5조 → 같은 시행령
- 같은 법 제3조             → 바로 앞에 이름이 나온 법
- 근로기준법 제60조 (괄호 없음, 취업규칙) → 그 법
- 제60조 (아무것도 없음)     → 바로 앞 참조와 접속어로만 이어지면 그 참조의 법, 아니면 자기 법
코퍼스에 없는 법(「산업안전보건법」 등), 없는 조문, 자기 자신은 간선으로 만들지 않는다.
"""

import re
from collections import defaultdict

from hr import corpus, grade

REF = re.compile(r"제(\d+)조(?:의(\d+))?")
BRACKET = re.compile(r"「([^」]+)」\s*$")
# "제2조제1항 및 제3조", "…제1항, 같은 조 제2항 단서, 제53조"처럼 앞 참조에 이어 붙은 경우
JOIN = re.compile(r"^(?:같은\s*조|단서|본문|전단|후단|각\s*호|[\s,ㆍ·및또는부터까지와과\d제항호목의])*$")
_KNOWN = sorted(grade._LAWS, key=len, reverse=True)  # 공백 뺀 법령명, 긴 것부터 ("근로기준법시행령" 먼저)


def _law_key(name):
    return grade.norm(name) if grade.norm(name) in grade._LAWS else None


def refs(chunk):
    """조문 하나가 참조하는 조문 id 목록 (순서 유지, 중복 없음)"""
    text, own = chunk["text"], grade.norm(chunk["law"])
    parent = own[:-len("시행령")] if own.endswith("시행령") else None
    out, last_named, prev_law, prev_end = [], None, None, None
    for m in REF.finditer(text):
        before = text[:m.start()]
        tail = grade.norm(before[-40:])
        b = BRACKET.search(before)
        if b:                                              # 「X」 제N조
            law = _law_key(b.group(1))
            last_named = law
        elif re.search(r"같은\s*법\s*$", before):
            law = last_named
        elif re.search(r"이\s*영\s*$", before):
            law = own
        elif re.search(r"(?<![가-힣])법\s*$", before) and not re.search(r"이\s*법\s*$", before):
            law = parent or own                            # 시행령의 "법 제N조" → 모법
        elif (n := next((k for k in _KNOWN if tail.endswith(k)), None)):
            law = last_named = n                           # 괄호 없는 법령명 (취업규칙)
        elif prev_end is not None and JOIN.match(text[prev_end:m.start()]):
            law = prev_law                                 # "…제2조 및 제3조": 앞 참조와 같은 법
        else:
            law = own                                      # "제N조", "이 법 제N조"
        prev_law, prev_end = law, m.end()
        if law is None:
            continue
        name, kind = grade._LAWS[law]
        cid = f"{name}({kind}) 제{m.group(1)}조" + (f"의{m.group(2)}" if m.group(2) else "")
        if cid in grade.IDS and cid != chunk["id"] and cid not in out:
            out.append(cid)
    return out


def build(chunks=None):
    """반환: (나가는 간선 id -> [id], 들어오는 간선 id -> [id])"""
    chunks = chunks or corpus.load()
    out = {c["id"]: refs(c) for c in chunks}
    inn = defaultdict(list)
    for src, dsts in out.items():
        for d in dsts:
            inn[d].append(src)
    return out, dict(inn)
