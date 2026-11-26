"""법령 마크다운(legalize-kr) → 조문 단위 검색 단위(chunk).

조문 하나 = chunk 하나. 근거 대조를 "법령명 + 조 번호"로 하기 때문에 조문 경계를 지킨다.
부칙과 "삭제"된 조문은 뺀다.
"""

import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAW_DIR = os.path.join(ROOT, "data", "laws")
COMPANY_DIR = os.path.join(ROOT, "data", "company")  # 가상 회사 취업규칙 (법령과 같은 형식)
ARTICLE = re.compile(r"^##### (제\d+조(?:의\d+)?)\s*(?:\((.*?)\))?\s*$")


def parse_law(path):
    text = open(path, encoding="utf-8").read()
    meta = dict(re.findall(r"^(제목|법령구분|시행일자|공포일자): ?'?([^'\n]*)'?$", text, re.M))
    body = text.split("\n## 부칙", 1)[0]  # 부칙(경과 규정 등)은 이번 범위에서 제외
    chunks, cur = [], None
    for line in body.splitlines():
        m = ARTICLE.match(line)
        if m:
            cur = {"article": m.group(1), "title": m.group(2) or "", "lines": []}
            chunks.append(cur)
        elif cur is not None and not line.startswith("#"):
            cur["lines"].append(line)
    out = []
    for c in chunks:
        body = "\n".join(l for l in c["lines"] if l.strip()).strip()
        if not body or re.fullmatch(r"삭제\s*<[^>]*>", body):
            continue
        law, kind = meta["제목"], meta["법령구분"]
        out.append({"id": f"{law}({kind}) {c['article']}", "law": law, "kind": kind, "article": c["article"],
                    "title": c["title"], "text": body, "effective": meta.get("시행일자", "")})
    return out


def build(path=os.path.join(ROOT, "data", "corpus.jsonl")):
    files = sorted(glob.glob(os.path.join(LAW_DIR, "*.md"))) + sorted(glob.glob(os.path.join(COMPANY_DIR, "*.md")))
    chunks = [c for f in files for c in parse_law(f)]
    assert len({c["id"] for c in chunks}) == len(chunks), "조문 id 중복"
    with open(path, "w", encoding="utf-8") as fp:
        for c in chunks:
            fp.write(json.dumps(c, ensure_ascii=False) + "\n")
    return chunks


def load(path=os.path.join(ROOT, "data", "corpus.jsonl")):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


if __name__ == "__main__":
    cs = build()
    print(len(cs), "조문")
    for law in sorted({(c["law"], c["kind"], c["effective"]) for c in cs}):
        print(" ", law, sum(1 for c in cs if (c["law"], c["kind"], c["effective"]) == law))
