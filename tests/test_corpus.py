from hr import corpus


def test_articles_parsed():
    cs = corpus.build()
    ids = {c["id"] for c in cs}
    assert "근로기준법(법률) 제60조" in ids and "예시전자 취업규칙(사내규정) 제7조" in ids
    c = next(c for c in cs if c["id"] == "근로기준법(법률) 제60조")
    assert c["title"] == "연차 유급휴가" and "15일의 유급휴가" in c["text"]
    assert not any(c["text"].startswith("삭제") and len(c["text"]) < 20 for c in cs)  # 삭제된 조문 제외
    assert all(c["effective"] for c in cs)
