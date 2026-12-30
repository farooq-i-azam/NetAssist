"""NetAssist local interface. Only the Run button can start an investigation."""

import streamlit as st

from agents import DEFAULT_LLM_TIMEOUT, DEFAULT_REPORT_TOKENS, DEFAULT_TOOL_TOKENS, TOOL_TOKEN_OPTIONS
from agents.llm import LLMConfig, MODELS
from agents.state import MAX_LLM_CALLS
from config import SCENARIOS, TOOLS
from ui import runner, views
from ui.settings import EXAMPLES, snapshot


def reset_display():
    for section in views.SECTIONS:
        st.session_state["show_" + section] = st.session_state.presentation == "Educational"


def display_settings() -> set[str]:
    st.radio("Presentation", ("Standard", "Educational"), horizontal=True,
             key="presentation", on_change=reset_display)
    with st.expander("Customize display"):
        visible = {name for name in views.SECTIONS
                   if st.checkbox(name, key="show_" + name)}
        st.button("Reset display", on_click=reset_display)
    return visible


def revoke_approval():
    st.session_state.confirm_live = False


def apply_example():
    chosen = st.session_state.example
    if chosen:
        question, scenario, tools = EXAMPLES[chosen]
        st.session_state.question = question
        st.session_state.tools = list(tools)
        if scenario and st.session_state.mode == "simulation":
            st.session_state.scenario = scenario
        revoke_approval()


def consume_approval():
    # Button callbacks run before the next render. A confirmation can only
    # authorize this one submission, including when validation or execution fails.
    st.session_state.submitted_approval = st.session_state.get("confirm_live", False)
    revoke_approval()


def execution_settings() -> dict:
    st.subheader("Investigation settings")
    model = st.selectbox("Model", MODELS, index=MODELS.index(LLMConfig().model))
    mode = st.radio("Execution mode", ["simulation", "live"], format_func=str.title,
                    key="mode", horizontal=True, on_change=revoke_approval)
    scenario, targets = None, ""
    if mode == "simulation":
        scenario = st.selectbox("Simulation scenario", SCENARIOS, key="scenario")
    else:
        st.warning("Live mode reads this host and may probe approved targets. No settings are changed.")
        targets = st.text_input("Approved targets", key="targets", on_change=revoke_approval,
                                placeholder="Hostnames or IPs, separated by commas",
                                help="Loopback is allowed by default. A question never grants target approval.")
        st.checkbox("Confirm live diagnostics for this run", key="confirm_live")
    task = st.selectbox("Task type", ["auto", "inspection", "troubleshooting"])
    strategy = st.selectbox("Retrieval strategy", ["direct", "assisted"])
    top_k = st.selectbox("Retrieved passages", range(1, 6), index=2)
    with st.expander("Permitted tools"):
        tools = st.multiselect("Available checks", TOOLS, default=list(TOOLS), key="tools")
        st.caption("The agent chooses from this list. The request can narrow it further.")
    with st.expander("Advanced settings"):
        context = st.number_input("Context window", 2048, 8192, 4096, step=256)
        maximum = st.number_input("Structured output tokens", 64, 1024, DEFAULT_REPORT_TOKENS, step=64)
        selection = st.selectbox("Tool-selection tokens", TOOL_TOKEN_OPTIONS,
                                 index=TOOL_TOKEN_OPTIONS.index(DEFAULT_TOOL_TOKENS))
        temperature = st.number_input("Temperature", 0.0, 1.0, 0.0, step=0.05)
        limit = st.number_input("LLM timeout (seconds)", 1, 600, DEFAULT_LLM_TIMEOUT)
        probe = st.number_input("Live probe timeout (seconds)", 1, 30, 3, disabled=mode != "live")
        visits = st.selectbox("Maximum investigations", [1, 2], index=1)
        calls = st.number_input("Maximum MCP dispatches", 1, 6, 6)
        rounds = st.selectbox("Maximum tool rounds per visit", [1, 2, 3], index=2)
        st.caption(f"CPU • Thinking off • Reformulation up to 96 tokens • {MAX_LLM_CALLS} LLM calls maximum")
    return dict(model=model, mode=mode, scenario=scenario, targets=targets, task=task, strategy=strategy,
                top_k=top_k, allowed_tools=tools, context=context, max_tokens=maximum,
                tool_tokens=selection, temperature=temperature, llm_timeout=limit, timeout=probe,
                max_investigations=visits, max_calls=calls, max_rounds=rounds)


def import_file():
    state = st.session_state
    state.pop("imported", None)
    state.pop("file_error", None)
    if state.upload:
        try:
            state.imported = runner.load_record(state.upload.getvalue())
            state.selected = "Saved record"
        except ValueError as exc:
            state.file_error = str(exc)


def current_record():
    state = st.session_state
    if "latest" in state and "imported" in state:
        selected = st.radio("Displayed result", ["Latest investigation", "Saved record"],
                            key="selected", horizontal=True)
        return state.imported if selected == "Saved record" else state.latest
    return state.get("imported") or state.get("latest")


def execute(question, settings, visible):
    state = st.session_state
    try:
        problem, config = snapshot(question, confirmed=state.pop("submitted_approval", False), **settings)
    except ValueError as error:
        st.error(str(error))
        return
    phase = st.empty()
    detail = st.empty()
    history = []

    def progress(elapsed, message):
        history.append((elapsed, message))
        phase.info(f"{views.phase_name(message)} · {elapsed:.1f} s elapsed")
        if "Detailed agent activity" in visible:
            detail.text(views.event_log(history[-8:]))

    phase.info("Starting investigation · Opening MCP session")
    try:
        state.latest = runner.run(problem, config, progress)
        state.selected = "Latest investigation"
    except runner.BusyError as error:
        st.warning(str(error))
    except Exception:
        st.error("Investigation could not start. Check the local Ollama service, selected model and MCP setup.")
    finally:
        phase.empty()
        detail.empty()


def main():
    st.set_page_config(page_title="NetAssist", layout="wide", initial_sidebar_state="expanded")
    state = st.session_state
    with st.sidebar:
        visible = display_settings()
        settings = execution_settings()

    st.title("NetAssist")
    st.markdown("Multi-Agent Network Inspection and Troubleshooting")
    st.selectbox("Example request", [None, *EXAMPLES], key="example",
                 placeholder="Choose an example", on_change=apply_example)
    question = st.text_area("Operator request", key="question", height=105,
                            placeholder="Describe a network problem or ask for a configuration check.")
    if settings["mode"] == "live":
        st.warning("Live • Read-only diagnostics on this host and explicitly approved targets.")
        st.text("Current target list: " + (settings["targets"].strip() or "Loopback only"))
    else:
        st.caption("Simulation · " + settings["scenario"] + " · Synthetic observations")
    run, saved = st.columns([1, 2], vertical_alignment="top")
    with run:
        start = st.button("Run investigation", type="primary", width="stretch", on_click=consume_approval)
    with saved:
        with st.expander("Import saved result"):
            st.file_uploader("Workflow JSON", type="json", key="upload", max_upload_size=5,
                             on_change=import_file, help="View a saved workflow or offline replay locally.")
            if state.get("file_error"):
                st.error(state.file_error)
    if start:
        execute(question, settings, visible)
    if record := current_record():
        views.display(record, visible)


if __name__ == "__main__":
    main()
