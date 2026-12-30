"""Knowledge Agent: one search, optional reformulation and cited interpretation."""

from time import perf_counter
from typing import Literal

from pydantic import Field, create_model

from agents.context import check_delivery, evidence_view, prepare_messages
from agents.llm import LLMService, compact, input_text
from agents.models import Claim, DiagnosticResult, KnowledgeFindings, KnowledgeResult, SourceRecord, TaskOption
from agents.policy import classify_task
from agents.prompts import QUERY, knowledge_prompt
from agents.references import check_references, problematic
from rag.models import RAGError


def transport_question(records) -> str | None:
    """Isolate a transport symptom from an application-heavy search question."""
    for record in reversed(records):
        observation = record.observation
        data = observation["data"]
        if observation["tool"] == "check_tcp_port" and data.get("outcome") == "refused":
            return (f"TCP connection {data['outcome']} on port {data['port']}. "
                    "What does a TCP connection refusal indicate?")
    return None


def passage_schema(sources: list[SourceRecord]) -> type[KnowledgeFindings]:
    """Expose only this search's actual passage IDs to native JSON generation."""
    labels = Literal[tuple(row.id for row in sources)]
    claim = create_model("PassageClaim", __base__=Claim,
                         references=(list[labels], Field(min_length=1, max_length=6)))
    return create_model("PassageFindings", __base__=KnowledgeFindings,
                        technical_findings=(list[claim], ...),
                        possible_explanations=(list[claim], ...),
                        alternatives=(list[claim], ...))


class KnowledgeAgent:
    def __init__(self, llm: LLMService, *, retriever=None):
        self.llm = llm
        self.retriever = retriever

    async def run(
        self, question: str, diagnostic_context: DiagnosticResult | str | None = None,
        *, strategy: Literal["direct", "assisted"] = "direct", top_k: int = 3,
        source_only: bool = False, task: TaskOption = "auto",
    ) -> KnowledgeResult:
        question = input_text(question)
        if strategy not in ("direct", "assisted") or type(top_k) is not int or not 1 <= top_k <= 5:
            raise ValueError("Use direct/assisted retrieval and top-k 1–5.")
        if not isinstance(diagnostic_context, (DiagnosticResult, str, type(None))):
            raise ValueError("Diagnostic context must be text or a DiagnosticResult.")
        diagnostic = diagnostic_context if isinstance(diagnostic_context, DiagnosticResult) else None
        records = diagnostic.evidence if diagnostic else []
        objective = question + " " + diagnostic.objective if diagnostic else question

        def context_for(view):
            if diagnostic:
                return {"mode": diagnostic.mode, "status": diagnostic.status, "evidence": view,
                        "errors": diagnostic.errors}
            return diagnostic_context

        def interpretation_context(view):
            # A worker can see every raw observation without being invited to
            # cite the supervisor's E labels as technical sources. The saved
            # context and the synthesis handoff retain the original IDs.
            if not source_only or not diagnostic:
                return context_for(view)
            return {"mode": diagnostic.mode, "status": diagnostic.status,
                    "observations": [row["observation"] for row in view],
                    "errors": diagnostic.errors}

        # Preserve the original context in the handoff. Each model call gets
        # its own fit check because the interpretation also includes passages.
        context = compact(context_for(evidence_view(records))) if diagnostic else diagnostic_context
        start = perf_counter()
        result = KnowledgeResult(model=self.llm.model, task_type=classify_task(question, task),
                                 question=question, diagnostic_context=context,
                                 strategy=strategy, search_query=question)
        result.execution.trace.append("Knowledge Agent started")
        try:
            if strategy == "assisted":
                try:
                    messages = prepare_messages(
                        self.llm.config, result.execution, "query formulation", records, objective,
                        lambda view: [
                            {"role": "system", "content": QUERY},
                            {"role": "user", "content": compact({"question": question, "context": context_for(view)})},
                        ], budget=96,
                    )
                    response = await self.llm.invoke(messages, result.execution, "query formulation", budget=96)
                    if response.tool_calls or response.invalid_tool_calls or not isinstance(response.content, str):
                        raise ValueError("Expected a plain search query.")
                    query = input_text(response.content)
                    if len(query.encode()) > 400:
                        raise ValueError("Reformulated query is too long.")
                    result.search_query = query
                except Exception as exc:
                    result.fallback = f"Query formulation failed; used original question ({exc})."
                    result.execution.trace.append(result.fallback)
            result.retrieval_attempted = True
            if self.retriever is None:
                from rag.retriever import Retriever
                self.retriever = Retriever()
            result.retrieval = self.retriever.retrieve(result.search_query, top_k)
            result.sources = [SourceRecord(id=f"S{i}", chunk=chunk)
                              for i, chunk in enumerate(result.retrieval.results, 1)]
            if not result.sources:
                raise RAGError("No technical passages retrieved.")
            result.execution.trace.append("Retrieved: " + ", ".join(
                f"{row.id}={row.chunk.id}" for row in result.sources))
            # Use compact source labels and full text. Original metadata remains
            # independently available in result.sources and result.retrieval.
            passages = [{"id": row.id, "source": row.chunk.source, "text": row.chunk.text}
                        for row in result.sources]
            schema = passage_schema(result.sources) if source_only else KnowledgeFindings
            messages = prepare_messages(
                self.llm.config, result.execution, "knowledge interpretation", records, objective,
                lambda view: [
                    {"role": "system", "content": knowledge_prompt(result.task_type, records)},
                    {"role": "user", "content": compact({
                        "question": question, "diagnostic_context": interpretation_context(view),
                        "passages": passages,
                    })},
                ], schema=schema,
            )
            findings = await self.llm.structured(
                messages, result.execution, "knowledge interpretation", schema,
            )
            # Store the stable handoff type, independent of this query's schema.
            result.findings = KnowledgeFindings.model_validate(findings.model_dump()) if source_only else findings
            allowed = {row.id for row in result.sources}
            result.citations = check_references(result.findings, allowed, [
                (result.findings.technical_findings, allowed),
                (result.findings.possible_explanations, allowed),
                (result.findings.alternatives, allowed),
            ])
            if problematic(result.citations) or not result.findings.technical_findings:
                result.errors.append("Technical findings lack valid source references.")
            if result.task_type == "troubleshooting" and not result.findings.limitations:
                result.errors.append("Troubleshooting knowledge requires a relevant limitation.")
            check_delivery(result, objective, records)
            if any(row.representation == "blocked" for row in result.execution.evidence_delivery):
                result.errors.append("Query formulation was blocked by the context limit.")
            result.status = "incomplete" if result.errors else "complete"
        except Exception as exc:
            result.errors.append(f"{type(exc).__name__}: {exc}")
            result.status = "incomplete" if result.sources else "error"
        finally:
            result.execution.seconds = perf_counter() - start
            result.execution.trace.append(f"Knowledge Agent finished ({result.status})")
        return result
