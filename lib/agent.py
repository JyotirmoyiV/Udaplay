"""Part 2: the stateful UdaPlay agent.

States:  REWRITE_QUERY -> RETRIEVE -> EVALUATE -> (WEB_SEARCH) -> ANSWER -> REMEMBER -> DONE
Session memory:   `agent.history` keeps every question/answer, so follow-ups work.
Long-term memory: web findings are saved (REMEMBER) and recalled in later sessions (RETRIEVE).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from .config import CONFIDENCE_THRESHOLD, chat, chat_json
from .workflow import StateMachine
from .long_term_memory import LongTermMemory
from .tools import GameAnswer, RetrievalEvaluation, build_toolbox
from .vector_store import VectorStoreManager


@dataclass
class AgentRun:
    """Everything that happened while answering one question (state + audit trail)."""

    question: str
    verbose: bool = True
    standalone: str = ""
    hits: list[dict] = field(default_factory=list)
    memory: list[dict] = field(default_factory=list)  # recalled long-term memories
    evaluation: RetrievalEvaluation | None = None
    web: list[dict] = field(default_factory=list)
    answer: GameAnswer | None = None
    states: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)  # one entry per reasoning step / tool call

    def log(self, state: str, message: str, tool: str | None = None) -> None:
        self.trace.append({"state": state, "tool": tool, "message": message})
        if self.verbose:
            prefix = f"[{state}]".ljust(15)
            print(f"{prefix}{'🔧 ' + tool + ': ' if tool else ''}{message}")

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "standalone_query": self.standalone,
            "state_path": self.states,
            "retrieval_evaluation": self.evaluation.model_dump() if self.evaluation else None,
            "answer": self.answer.model_dump() if self.answer else None,
        }


class UdaPlayAgent:
    def __init__(self, kb: VectorStoreManager, verbose: bool = True,
                 threshold: float = CONFIDENCE_THRESHOLD, memory: LongTermMemory | None = None):
        self.kb = kb
        self.memory = memory  # optional persistent long-term memory
        self.tools = build_toolbox(kb, memory)
        self.verbose = verbose
        self.threshold = threshold
        self.history: list[dict] = []  # session memory
        self.machine = self._build_machine()

    # ---------------------------------------------------------------- public API
    def ask(self, question: str) -> AgentRun:
        run = AgentRun(question=question, verbose=self.verbose)
        self.machine.run(run)
        self.history.append({"question": question, "answer": run.answer.answer})
        return run

    def reset_session(self) -> None:
        self.history.clear()

    # ------------------------------------------------------------ state machine
    def _build_machine(self) -> StateMachine:
        m = StateMachine(start="REWRITE_QUERY")

        @m.state("REWRITE_QUERY", goes_to=["RETRIEVE"])
        def rewrite(run: AgentRun) -> str:
            if not self.history:
                run.standalone = run.question
                run.log("REWRITE_QUERY", "First question in the session, nothing to resolve.")
                return "RETRIEVE"
            recent = "\n".join(
                f"User: {t['question']}\nUdaPlay: {t['answer']}" for t in self.history[-4:]
            )
            run.standalone = chat(
                "Rewrite the user's latest question as a fully self-contained question about video "
                "games ONLY if it depends on the conversation (pronouns such as 'it' or 'its', "
                "phrases like 'that game', 'the sequel', 'and who...?'). If the question already "
                "names what it is about, return it EXACTLY unchanged. Never add a game, company or "
                "platform the user did not refer to. Return only the question.",
                f"Conversation:\n{recent}\n\nLatest question: {run.question}",
            )
            run.log("REWRITE_QUERY", f"Used session memory -> “{run.standalone}”")
            return "RETRIEVE"

        @m.state("RETRIEVE", goes_to=["EVALUATE"])
        def retrieve(run: AgentRun) -> str:
            run.hits = self.tools["retrieve_game"].func(query=run.standalone, k=3)
            found = ", ".join(f"{h['name']} ({h['similarity']})" for h in run.hits)
            run.log("RETRIEVE", f"top matches: {found}", tool="retrieve_game")
            if "recall_memory" in self.tools:
                run.memory = self.tools["recall_memory"].func(query=run.standalone)
                recalled = ", ".join(m["name"] for m in run.memory) or "nothing relevant stored yet"
                run.log("RETRIEVE", recalled, tool="recall_memory")
            return "EVALUATE"

        @m.state("EVALUATE", goes_to=["WEB_SEARCH", "ANSWER"])
        def evaluate(run: AgentRun) -> str:
            run.evaluation = self.tools["evaluate_retrieval"].func(
                query=run.standalone, documents=run.hits + run.memory
            )
            ev = run.evaluation
            run.log(
                "EVALUATE",
                f"sufficient={ev.sufficient}, confidence={ev.confidence:.2f}. {ev.reasoning}",
                tool="evaluate_retrieval",
            )
            if ev.sufficient and ev.confidence >= self.threshold:
                run.log("EVALUATE", "Internal knowledge is good enough -> skip web search.")
                return "ANSWER"
            run.log("EVALUATE", f"Not good enough (threshold {self.threshold}) -> falling back to web.")
            return "WEB_SEARCH"

        @m.state("WEB_SEARCH", goes_to=["ANSWER"])
        def web_search(run: AgentRun) -> str:
            try:
                run.web = self.tools["game_web_search"].func(query=run.standalone)
                urls = "; ".join(w["url"] for w in run.web) or "no results"
                run.log("WEB_SEARCH", urls, tool="game_web_search")
            except Exception as exc:  # network / quota problems must not crash the session
                run.web = []
                run.log("WEB_SEARCH", f"search failed ({type(exc).__name__}: {exc})", tool="game_web_search")
            return "ANSWER"

        @m.state("ANSWER", goes_to=["REMEMBER"])
        def answer(run: AgentRun) -> str:
            memory_urls = [u for mem in run.memory for u in mem["sources"]]
            allowed = list(dict.fromkeys(
                [f"Internal dataset: {h['name']}" for h in run.hits]
                + [w["url"] for w in run.web] + memory_urls
            ))
            context = "INTERNAL DATASET (may be irrelevant to the question; use only if it truly applies):\n"
            context += "\n".join(f"[Internal dataset: {h['name']}] {h['document']}" for h in run.hits)
            if run.memory:
                context += "\n\nLONG-TERM MEMORY (earlier web findings, dated; use only if they truly apply):\n"
                context += "\n".join(
                    "".join(f"[{u}]" for u in mem["sources"]) + f" {mem['document']}" for mem in run.memory
                )
            if run.web:
                context += "\n\nWEB RESULTS:\n" + "\n".join(
                    f"[{w['url']}] {w['title']}: {w['content']}" for w in run.web
                )
            result = chat_json(
                f"You are UdaPlay, a video-game research assistant. Today's date is {date.today():%B %d, %Y}; "
                "use it for tense (a release date already past is 'released', not 'set for release'). "
                "Answer using ONLY the context provided. If only part of the question is supported "
                "by the context, answer that part, say clearly which part is not supported (never "
                "guess it) and use confidence 'medium' or 'low'. Combine internal and web information when both help, and say which fact "
                "came from where; when you rely on long-term memory, mention the date it was learned. If the context does not answer the question, say so plainly and "
                "set confidence to 'low'. Never invent facts. In 'sources', list only the bracketed "
                f"source labels you actually relied on, copied exactly, from this list: {allowed}.",
                f"Original question: {run.question}\nStandalone question: {run.standalone}\n\n{context}",
                GameAnswer,
            )
            result.sources = [s for s in result.sources if s in allowed]  # drop invented citations
            result.used_web_search = bool(run.web)
            result.used_memory = any(s in memory_urls for s in result.sources)
            run.answer = result
            run.log("ANSWER", f"confidence={result.confidence}, sources={len(result.sources)}")
            return "REMEMBER"

        @m.state("REMEMBER", goes_to=[])
        def remember(run: AgentRun) -> str:
            a = run.answer
            web_urls = {w["url"] for w in run.web}
            cited_web = [s for s in a.sources if s in web_urls]
            if self.memory is None:
                run.log("REMEMBER", "Long-term memory is switched off.")
            elif cited_web and a.confidence != "low":
                self.memory.remember(run.standalone, a.answer, cited_web)
                run.log("REMEMBER", f"Saved this web finding for future sessions ({len(cited_web)} source(s)).",
                        tool="remember")
            else:
                run.log("REMEMBER", "Nothing new to store (answer came from the dataset/memory, "
                                    "or was low confidence / uncited).")
            return "DONE"

        return m
