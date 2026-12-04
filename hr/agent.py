"""HR Context Agent (LangGraph).

agent(LLM) → 도구 → agent ... → submit_answer → check → 끝
check: 인용한 조문이 실제로 있고, 이번 실행에서 실제로 읽은 조문인지 코드가 확인한다.
       아니면 이유를 돌려주고 한 번 고쳐 쓰게 한다 (exp-ops의 근거 대조와 같은 원칙).
"""

import json
import os
import time
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from hr import grade, hrdb
from hr.tools import make_tools

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT, ".env"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")
PRICE = {"gpt-5-mini": (0.25, 2.00)}  # $/1M 토큰 (입력, 출력)
MAX_REVISIONS = 1
MAX_STEPS = 30  # LangGraph recursion limit (노드 실행 횟수)

SYSTEM = """너는 예시전자 주식회사의 인사(HR) 담당 Agent다. 오늘은 {today}이다. {user_line}
직원 질문에 한국어로 답하고, 근거가 된 법령·사내 규정 조문을 인용한다. 필요하면 직원 본인의 HR 정보를 조회하고 휴가를 신청한다.

일하는 방식
- 답하기 전에 반드시 search_documents로 근거를 찾는다. 기억에 있는 법 지식으로 답하지 않는다 (법은 자주 개정된다).
- 조문이 다른 조문을 가리키면("근로기준법 제60조에 따른다" 등) get_article로 그 조문을 직접 읽는다.
- 사내 규정이 법령의 기준에 못 미치면 법령이 우선한다. 사내 규정만 보고 결론 내리지 말고 관련 법령을 확인한다.
- 직원 본인에 관한 질문(잔여 연차, 수습 여부 등)은 get_my_employee_info로 확인한다.
- 휴가 신청은 직원이 신청을 요청했을 때만 request_my_leave로 한다. 신청이 거부되면 그 이유를 전한다.
- 문서와 HR 정보로 답할 수 없으면 지어내지 말고 answerable=false로 "문서에 없다"고 답한다.
- 마지막에 반드시 submit_answer로 답을 제출한다. citations에는 실제로 읽은 조문을 "[...]" 안의 id 그대로 쓴다."""


@tool
def submit_answer(answer: str, citations: list[str], answerable: bool) -> str:
    """최종 답을 제출한다. citations: 근거 조문 id 목록 (예: "근로기준법(법률) 제60조").
    answerable: 질문의 핵심에 근거를 가지고 답했으면 true. 부가 정보(예: 본인 확인이 안 돼 잔여 일수 조회 불가)를 못 얻었어도
    핵심에 답했으면 true. 문서와 HR 정보 어디에도 근거가 없어 답하지 못했을 때만 false."""
    return "제출됨"


class State(TypedDict):
    messages: Annotated[list, add_messages]
    final: dict | None
    revisions: int


def build_graph(llm, tools, seen):
    tool_node = ToolNode(tools)
    bound = llm.bind_tools(tools + [submit_answer])

    def agent(state):
        return {"messages": [bound.invoke(state["messages"])]}

    def route(state):
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", None) or []
        if any(c["name"] == "submit_answer" for c in calls):
            return "check"
        return "tools" if calls else "nudge"

    def nudge(state):
        # 도구 없이 글로만 답한 경우: 한 번만 제출을 요구하고, 또 그러면 그 글을 답으로 본다
        if state["revisions"] >= MAX_REVISIONS:
            text = state["messages"][-1].content
            return {"final": {"answer": text, "citations": [], "answerable": True, "unsubmitted": True}}
        return {"messages": [HumanMessage("submit_answer 도구로 답을 제출하라.")], "revisions": state["revisions"] + 1}

    def check(state):
        last = state["messages"][-1]
        call = next(c for c in last.tool_calls if c["name"] == "submit_answer")
        out = call["args"]
        problems = []
        for cite in out.get("citations") or []:
            cid = cite if cite in seen else grade.cite_to_id(cite)  # 대화 업무지식 id는 법령 형식이 아님
            if cid is None:
                problems.append(f"'{cite}': 존재하지 않는 조문")
            elif cid not in seen:
                problems.append(f"'{cite}': 이번에 검색하거나 읽은 적 없는 조문 (기억으로 인용하지 말고 get_article로 읽고 확인할 것)")
        # 같은 메시지의 다른 도구 호출에도 응답을 붙여야 다음 LLM 호출이 깨지지 않는다
        replies = [ToolMessage("제출 확인" if c["name"] == "submit_answer" else "실행하지 않음 (제출과 함께 호출됨)",
                               tool_call_id=c["id"]) for c in last.tool_calls]
        if problems and state["revisions"] < MAX_REVISIONS:
            return {"messages": replies + [HumanMessage("제출한 답의 인용이 검증에서 거부됐다. 고쳐서 다시 제출하라.\n- " + "\n- ".join(problems))],
                    "revisions": state["revisions"] + 1}
        return {"messages": replies, "final": {**out, "check_problems": problems}}

    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("tools", tool_node)
    g.add_node("check", check)
    g.add_node("nudge", nudge)
    g.set_entry_point("agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", "check": "check", "nudge": "nudge"})
    g.add_edge("tools", "agent")
    g.add_conditional_edges("check", lambda s: END if s["final"] else "agent")
    g.add_conditional_edges("nudge", lambda s: END if s["final"] else "agent")
    return g.compile()


def run(question, user_id, retriever, con, llm=None, on_step=None):
    """질문 하나. 반환: 최종 답, 도구 호출 기록, 토큰, 비용, 시간
    on_step(name, args): 도구 호출이 나올 때마다 불린다 (웹 UI 진행 표시용)"""
    from langchain_openai import ChatOpenAI
    llm = llm or ChatOpenAI(model=MODEL)
    tools, seen = make_tools(retriever, con, user_id)
    graph = build_graph(llm, tools, seen)
    user_line = f"질문한 직원 사번: {user_id}." if user_id else "질문한 직원은 확인되지 않았다."
    msgs = [SystemMessage(SYSTEM.format(today=hrdb.TODAY.isoformat(), user_line=user_line)), HumanMessage(question)]
    t0 = time.time()
    try:
        state, n = None, 0
        for state in graph.stream({"messages": msgs, "final": None, "revisions": 0}, {"recursion_limit": MAX_STEPS},
                                  stream_mode="values"):
            new, n = state["messages"][n:], len(state["messages"])
            for m in new:
                if on_step and isinstance(m, AIMessage):
                    for c in m.tool_calls:
                        on_step(c["name"], c["args"])
        final = state["final"]
        messages = state["messages"]
    except Exception as e:  # 단계 한도 초과, API 오류 → 이 문항의 실패로 기록
        final, messages = {"answer": "", "citations": [], "answerable": True, "error": f"{type(e).__name__}: {e}"[:300]}, msgs
    ais = [m for m in messages if isinstance(m, AIMessage)]
    tin = sum((m.usage_metadata or {}).get("input_tokens", 0) for m in ais)
    tout = sum((m.usage_metadata or {}).get("output_tokens", 0) for m in ais)
    pin, pout = PRICE.get(MODEL, (0, 0))
    steps = [{"tool": c["name"], "args": c["args"]} for m in ais for c in (m.tool_calls or [])]
    return {"final": final, "steps": steps, "seen": sorted(seen), "llm_calls": len(ais),
            "cost_usd": round((tin * pin + tout * pout) / 1e6, 5), "latency_s": round(time.time() - t0, 1)}


if __name__ == "__main__":
    import sys
    from hr.retrieval import Retriever
    con = hrdb.reset()
    r = run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None, Retriever("hybrid"), con)
    print(json.dumps(r, ensure_ascii=False, indent=1))
