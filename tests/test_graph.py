"""조문 참조 그래프: 원문을 직접 읽고 확인한 간선 (LLM, API 없음)"""
from hr import corpus, graph
from hr.retrieval import Retriever

BY = {c["id"]: c for c in corpus.load()}
OUT, INN = graph.build()
G, GS, NM = "근로기준법(법률)", "근로기준법 시행령(대통령령)", "남녀고용평등과 일ㆍ가정 양립 지원에 관한 법률(법률)"


def test_company_rule_to_law_without_brackets():
    assert OUT["예시전자 취업규칙(사내규정) 제6조"] == [f"{G} 제60조"]


def test_decree_law_prefix_means_parent_law():
    assert f"{G} 제78조" in OUT[f"{GS} 제44조"]


def test_bracketed_law_name():
    assert f"{G} 제94조" in OUT["최저임금법(법률) 제6조의2"]


def test_bare_article_after_join_inherits_previous_law():
    # "법 제53조제1항, 같은 조 제2항제1호 단서, 제53조…" 같은 나열에서 뒤쪽도 모법
    assert f"{G} 제53조" in OUT[f"{GS} 제8조의2"]


def test_law_outside_corpus_and_its_same_law_are_dropped():
    # 「감염병의 예방 및 관리에 관한 법률」 제2조 … 같은 법 제2조 → 코퍼스 밖. 남녀고용평등법 제2조로 잘못 잇지 않는다
    assert f"{NM} 제2조" not in OUT[f"{NM} 제22조의2"]
    assert f"{G} 제2조" in OUT[f"{NM} 제22조의2"]  # 같은 조문 뒤쪽의 「근로기준법」 제2조는 잡는다


def test_no_self_edges_and_all_targets_exist():
    assert all(s not in ds and all(d in BY for d in ds) for s, ds in OUT.items())
    assert all(d in OUT[s] for d, srcs in INN.items() for s in srcs)  # 들어오는 간선은 나가는 간선을 뒤집은 것


def test_expansion_puts_referenced_article_right_after_and_keeps_k():
    got = [c["id"] for c in Retriever("bm25", expand="out").search("연차 유급휴가는 입사일 기준으로 부여", 5)]
    assert len(got) == 5
    i = got.index("예시전자 취업규칙(사내규정) 제6조")
    assert got[i + 1] == f"{G} 제60조"
