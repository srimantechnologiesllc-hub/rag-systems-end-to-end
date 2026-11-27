"""Lab: agentic RAG as a LangGraph graph: decide, retrieve, grade, rewrite (capped), answer.

Lesson: https://www.qlearnai.com/c/venky/rag-systems-end-to-end/27/
Reuses lesson 26's vector store, built from the same four documents.
"""
import os
from typing import Literal
from langchain.tools import tool
from langchain.messages import HumanMessage
from langchain_anthropic import ChatAnthropic
from langgraph.graph import MessagesState, StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field
from lesson26_langchain import vector_store


@tool
def retrieve_policy(query: str) -> str:
    """Search the Brightline policy handbook."""
    found = vector_store.similarity_search(query, k=2)
    return "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in found)


MAX_REWRITES = 2


class State(MessagesState):        # the chat messages, plus our own counter
    rewrites: int


model = ChatAnthropic(model=os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5"))


def latest_question(state):
    return next(m.content for m in reversed(state["messages"]) if m.type == "human")


def generate_query_or_respond(state: State):
    return {"messages": [model.bind_tools([retrieve_policy]).invoke(state["messages"])]}


def rewrite_question(state: State):
    reply = model.invoke("Rewrite this question so a policy search finds better results. "
                         f"Reply with the question only:\n{latest_question(state)}")
    return {"messages": [HumanMessage(reply.text)], "rewrites": state.get("rewrites", 0) + 1}


def generate_answer(state: State):
    reply = model.invoke("Answer using only this context. If it isn't there, say you don't know.\n\n"
                         f"Context:\n{state['messages'][-1].content}\n\nQuestion: {latest_question(state)}")
    return {"messages": [reply]}


class GradeDocuments(BaseModel):
    """Whether the retrieved documents help answer the question."""
    binary_score: Literal["yes", "no"] = Field(description="'yes' if relevant, else 'no'")


def grade_documents(state: State) -> Literal["generate_answer", "rewrite_question"]:
    if state.get("rewrites", 0) >= MAX_REWRITES:
        return "generate_answer"                      # the cap: stop rewriting
    grade = model.with_structured_output(GradeDocuments, method="json_schema").invoke(
        f"Question: {latest_question(state)}\n\nDocuments:\n{state['messages'][-1].content}\n\n"
        "Do the documents help answer the question?")
    return "generate_answer" if grade.binary_score == "yes" else "rewrite_question"


workflow = StateGraph(State)
workflow.add_node(generate_query_or_respond)
workflow.add_node("retrieve", ToolNode([retrieve_policy]))
workflow.add_node(rewrite_question)
workflow.add_node(generate_answer)
workflow.add_edge(START, "generate_query_or_respond")
workflow.add_conditional_edges("generate_query_or_respond", tools_condition, {"tools": "retrieve", END: END})
workflow.add_conditional_edges("retrieve", grade_documents)
workflow.add_edge("rewrite_question", "generate_query_or_respond")
workflow.add_edge("generate_answer", END)
graph = workflow.compile()


def run(question):
    for update in graph.stream({"messages": [HumanMessage(question)], "rewrites": 0},
                               stream_mode="updates"):
        for node, out in update.items():
            last = out["messages"][-1] if out and out.get("messages") else None
            print(f"{node}: {getattr(last, 'tool_calls', None) or (last.text[:60] if last else '')}")


if __name__ == "__main__":
    print(retrieve_policy.invoke({"query": "VPN error 0x80"})[:70])
    print(graph.get_graph().draw_mermaid())
    run("Can I expense wine with dinner on a trip?")
