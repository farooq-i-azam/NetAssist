"""Small, fixed section-level relevance set for the instructor knowledge base."""

from statistics import mean
from time import perf_counter

from rag.retriever import Retriever

# These relevance labels were written before running the evaluation. A hit
# requires one of the listed source/section pairs, regardless of chunk ordinal.
DNS = ("dns_troubleshooting.md", "Resolver configuration and name resolution failures")
DNS_CASE = ("troubleshooting_cases.md", "Combining name resolution and reachability evidence")
DNS_CODE = ("dns_troubleshooting.md", "Timeout, NXDOMAIN and other DNS outcomes")
ROUTE = ("routing_troubleshooting.md", "Missing default gateway and external reachability")
LINK_CASE = ("troubleshooting_cases.md", "Investigating a link or routing problem")
LINK = ("networking_fundamentals.md", "Interface state and address assignment")
TCP = ("tcp_udp_troubleshooting.md", "Connection refusal versus timeout")
TCP_CASE = ("troubleshooting_cases.md", "Investigating a service and recording the conclusion")
ICMP = ("tcp_udp_troubleshooting.md", "Comparing ICMP, TCP and application evidence")
BASIC = ("networking_fundamentals.md", "Connectivity observations and their scope")
HTTP = ("http_troubleshooting.md", "From name resolution to an HTTP exchange")
HTTP_TLS = ("http_troubleshooting.md", "TLS and application-layer failures")
HTTP_CASE = ("http_troubleshooting.md", "Investigating service availability using independent observations")

QUERIES = [
    ("Why can I reach an IP address but not resolve a domain name?", (DNS, DNS_CASE)),
    ("Numeric addresses work but named websites fail. What should I investigate?", (DNS, DNS_CASE)),
    ("How does a DNS timeout differ from NXDOMAIN?", (DNS_CODE,)),
    ("My computer can communicate with local devices but not external networks. What could be wrong?", (ROUTE, LINK_CASE)),
    ("Machines on my subnet are reachable, but destinations beyond the LAN fail.", (ROUTE, LINK_CASE)),
    ("What does NO-CARRIER on a wired network interface indicate?", (LINK, LINK_CASE)),
    ("Ethernet shows link up but has no usable IP address. What might cause this?", (LINK, LINK_CASE)),
    ("What does a TCP connection refusal indicate?", (TCP, TCP_CASE)),
    ("The remote port rejects my connection immediately. Could the listener be absent?", (TCP, TCP_CASE)),
    ("Why might a TCP connection attempt time out without an answer?", (TCP, TCP_CASE)),
    ("Does a failed ping necessarily mean that a host is offline?", (ICMP, BASIC)),
    ("A server accepts connections but ignores ICMP echo requests. Is this possible?", (ICMP, BASIC)),
    ("Why might a website fail even when its TCP port is reachable?", (HTTP, HTTP_TLS, HTTP_CASE)),
    ("TCP connects on port 443 but the browser reports a certificate problem.", (HTTP_TLS, HTTP_CASE)),
    ("How should I interpret a probe that could not run due to a permission error?", (BASIC, TCP_CASE)),
]


def evaluate(retriever: Retriever) -> dict:
    """Compute first relevant rank, hit rates and reciprocal rank within top 3."""
    start = perf_counter()
    cases = []
    for query, expected in QUERIES:
        report = retriever.retrieve(query, 3)
        relevant = [result.rank for result in report.results
                    if (result.source, result.section) in expected]
        cases.append({
            "query": query, "expected": expected,
            "first_relevant_rank": min(relevant, default=None),
            "matches": [{"rank": result.rank, "id": result.id, "source": result.source,
                         "section": result.section, "cosine_distance": result.cosine_distance}
                        for result in report.results],
            "seconds": report.total_seconds,
        })
    ranks = [case["first_relevant_rank"] for case in cases]
    return {
        "queries": len(cases),
        "top_1_hit_rate": mean(rank == 1 for rank in ranks),
        "top_3_hit_rate": mean(rank is not None for rank in ranks),
        "mrr_at_3": mean(1 / rank if rank else 0 for rank in ranks),
        "mean_retrieval_seconds": mean(case["seconds"] for case in cases),
        "total_seconds": perf_counter()-start,
        "cases": cases,
    }
