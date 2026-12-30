"""Measured call statistics and separate context estimates for the classroom."""

import altair as alt
import pandas as pd
import streamlit as st

from ui.runner import OfflineReplay, Record

NA = "Not available"


def invocation_rows(state):
    """Visit each original agent execution once, excluding cumulative copies."""
    agents = [state.plan, *state.diagnostics, *state.knowledge, *state.reports]
    calls = [call for agent in agents if agent for call in agent.execution.invocations]
    return [(f"{i} · {call.phase}", call) for i, call in enumerate(calls, 1)]


def display_value(value):
    if value is None:
        return NA
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def chart(title, rows, units, capacity=None):
    """Use only known measurements. A context ceiling is a marker, not consumption."""
    st.markdown("**" + title + "**")
    if not rows:
        st.text(NA)
        return
    labels = list(dict.fromkeys(row["Call"] for row in rows))
    base = alt.Chart(pd.DataFrame(rows)).encode(y=alt.Y("Call:N", sort=labels, title=None,
                                                       axis=alt.Axis(labelLimit=300)))
    bars = base.mark_bar().encode(
        x=alt.X("Value:Q", title=units, stack="zero"),
        color=alt.Color("Measure:N", legend=alt.Legend(orient="top", title=None),
                        scale=alt.Scale(range=["#006D72", "#D28A27"])),
        order=alt.Order("Order:Q"),
        tooltip=["Call:N", "Measure:N", "Value:Q"],
    )
    if capacity:
        marker = alt.Chart(pd.DataFrame(capacity)).mark_tick(color="#142D3B", thickness=3).encode(
            x="Capacity:Q", y=alt.Y("Call:N", sort=labels), tooltip=["Call:N", "Capacity:Q"])
        bars = bars + marker
    st.altair_chart(bars.properties(height=max(90, 32 * len(labels))), width="stretch", theme=None)


def series(rows, fields):
    return [{"Call": label, "Measure": name, "Value": getattr(call, key), "Order": i}
            for label, call in rows for i, (name, key) in enumerate(fields)
            if getattr(call, key) is not None]


def performance(record: Record):
    state = record.result
    if isinstance(state, OfflineReplay):
        st.info("Controlled offline replay. No measured model inference or full workflow timings.")
        st.text(f"Recorded supervisor responses: {state.responses_consumed}")
        return
    counts = state.counters
    def count(key):
        return getattr(counts, key) if key in counts.model_fields_set else NA

    duration = f"{state.seconds:.2f}" if "seconds" in state.model_fields_set else NA
    retries = sum(event.startswith("Corrective retry after:") for event in state.trace)
    if state.plan:
        retries += sum(event.startswith("One bounded retry") for event in state.plan.execution.trace)
    metrics = [
        ("Workflow seconds", duration), ("Agent invocations", count("agent_invocations")),
        ("Investigations", count("investigations")), ("MCP dispatches", count("mcp_calls")),
        ("Retrievals", count("retrievals")), ("LLM invocations", count("llm_calls")),
        ("Corrective attempts", retries if "trace" in state.model_fields_set else NA),
    ]
    for col, (name, value) in zip(st.columns(4) + st.columns(3), metrics):
        col.metric(name, value)
    rows = invocation_rows(state)
    if rows:
        fields = {
            "Model": "model", "Seconds": "seconds", "Estimated prompt": "estimated_prompt_tokens",
            "Actual prompt": "prompt_tokens", "Generated": "generated_tokens", "Ceiling": "generation_limit",
            "Context": "context_limit", "Load (s)": "load_seconds", "Prompt (s)": "prompt_seconds",
            "Generation (s)": "generation_seconds", "Tokens/s": "generation_rate",
        }
        table = [{"Phase": label, **{name: display_value(getattr(call, key)) for name, key in fields.items()},
                  "Termination": call.error or call.done_reason or NA} for label, call in rows]
        st.dataframe(table, hide_index=True)
        chart("Invocation time", series(rows, [("Duration", "seconds")]), "Seconds")
        chart("Reported tokens", series(rows, [("Prompt", "prompt_tokens"), ("Generated", "generated_tokens")]),
              "Tokens")
        st.caption("Estimated input and reserved output are budget figures. The dark marker is the context limit.")
        chart("Context budget", series(rows, [("Estimated input", "estimated_prompt_tokens"),
                                              ("Reserved output", "generation_limit")]), "Tokens",
              [{"Call": label, "Capacity": call.context_limit} for label, call in rows
               if call.context_limit is not None])
    else:
        st.text("Invocation details: " + NA)
    deliveries = [d for a in [*state.diagnostics, *state.knowledge, *state.reports]
                  for d in a.execution.evidence_delivery]
    if deliveries:
        data = [{"Phase": f"{i} · {d.phase}", "Delivery": d.representation, "Original bytes": d.original_bytes,
                 "Sent bytes": d.model_bytes, "Omitted fields": ", ".join(d.omitted_fields)}
                for i, d in enumerate(deliveries, 1)]
        st.dataframe(data, hide_index=True)
        # Stack the delivered bytes with the difference to show the original total.
        chart("Evidence delivery", [{"Call": row["Phase"], "Measure": name, "Value": value, "Order": order}
                                    for row in data for order, (name, value) in enumerate([
                                        ("Delivered", row["Sent bytes"]),
                                        ("Omitted", row["Original bytes"] - row["Sent bytes"])])], "Bytes")
    else:
        st.text("Evidence delivery: " + NA)
