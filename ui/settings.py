"""Execution settings are validated by the same contracts as the CLI."""

from agents import DEFAULT_LLM_TIMEOUT, DEFAULT_REPORT_TOKENS, DEFAULT_TOOL_TOKENS
from agents.llm import LLMConfig, input_text
from agents.models import DiagnosticConfig
from agents.policy import restrict
from agents.state import WorkflowConfig
from config import TOOLS, LiveConfig, normalize_host

# Examples are form suggestions only. None can select live mode or approve a target.
EXAMPLES = {
    "Live inspection": (
        "Inspect my actual network interfaces and IPv4 routing table.",
        None, ("get_network_interfaces", "get_routing_table")),
    "Healthy network": (
        "Check whether TCP port 443 on example.com is reachable.",
        "healthy_network", ("check_tcp_port", "resolve_hostname")),
    "DNS failure": (
        "Why does example.com fail to resolve? Check local DNS configuration and resolve example.com only. Do not ping.",
        "dns_failure", ("get_dns_configuration", "resolve_hostname")),
    "Missing gateway — inspection": (
        "Is a default gateway configured?", "missing_gateway", ("get_routing_table",)),
    "Missing gateway — troubleshooting": (
        "Local devices work but external networks do not. Inspect only the IPv4 routing table. Is a default gateway configured?",
        "missing_gateway", ("get_routing_table",)),
    "Disconnected interface": (
        "Inspect the network interfaces and explain why the wired interface may not be working.",
        "disconnected_interface", ("get_network_interfaces",)),
    "Service unavailable": (
        "Why is HTTPS unavailable? Only resolve example.com and check TCP port 443 using the hostname example.com, not an IP. Do not ping.",
        "service_unavailable", ("resolve_hostname", "check_tcp_port")),
}


def build_config(
    *, mode="simulation", scenario=None, model=None, task="auto", strategy="direct",
    top_k=3, allowed_tools=TOOLS, targets="", confirmed=False, timeout=3,
    context=4096, max_tokens=DEFAULT_REPORT_TOKENS, tool_tokens=DEFAULT_TOOL_TOKENS,
    temperature=0.0, llm_timeout=DEFAULT_LLM_TIMEOUT, max_investigations=2,
    max_calls=6, max_rounds=3,
) -> WorkflowConfig:
    """Build a fresh, immutable snapshot. Authorization comes only from the operator."""
    live = None
    if mode == "live":
        if confirmed is not True:
            raise ValueError("Confirm live diagnostics for this investigation.")
        hosts = frozenset(normalize_host(host) for host in targets.replace(",", " ").split())
        live = LiveConfig(hosts, timeout)
    elif targets or confirmed:
        raise ValueError("Target approval requires live mode.")
    diagnostic = DiagnosticConfig(mode=mode, scenario=scenario, live=live, allowed_tools=tuple(allowed_tools),
                                  max_calls=max_calls, max_rounds=max_rounds, tool_tokens=tool_tokens)
    llm = LLMConfig(**({"model": model} if model is not None else {}), context=context,
                    max_tokens=max_tokens, temperature=temperature, timeout=llm_timeout)
    return WorkflowConfig(diagnostic, llm, strategy, top_k, max_investigations, task)


def snapshot(question: str, **settings) -> tuple[str, WorkflowConfig]:
    """Check the byte limit and scope before starting any work."""
    problem = input_text(question)
    config = build_config(**settings)
    restrict(problem, config.diagnostic)
    return problem, config
