# DNS troubleshooting

## Resolver configuration and name resolution failures

The Domain Name System maps names to various record types, including IPv4 A and IPv6 AAAA records. An application normally asks a local resolver to find addresses. On Linux, the Name Service Switch may consult a hosts file, DNS or other configured sources. A working IP connection alongside failed hostname resolution suggests that the name-resolution path requires investigation. The observation alone does not identify which component failed.

Inspect the client's DNS configuration and attempt an approved hostname lookup. A missing resolver configuration can prevent requests from reaching a suitable DNS server. A configured address may refer to a local stub such as 127.0.0.53, which can forward queries to upstream servers. The stub entry is therefore insufficient to identify the actual destination or confirm the upstream service is healthy. Systemd-resolved may use per-link servers and routing domains, so different names can be sent through different resolver paths.

Reachability of an approved IP can provide supporting evidence that some network traffic succeeds. It does not prove that DNS requests are permitted or that the chosen resolver is serving the expected domain. A problem might be local to the application, operating-system resolver, network path, recursive service or authoritative server. Compare DNS configuration with observed lookup results before attributing the fault.

## Timeout, NXDOMAIN and other DNS outcomes

A DNS timeout means that the requesting component waited without receiving a usable response before its deadline. Possible explanations include a stopped resolver, packet filtering, an unreachable DNS server, overload or an excessive delay upstream. This outcome provides no direct statement about whether a requested name exists.

NXDOMAIN is the DNS response code for a nonexistent domain name in the queried DNS context. It represents a received negative response. A different negative result is a successful DNS response containing no record of the requested type. For example, a name might have an IPv6 address and no IPv4 address. SERVFAIL indicates that a DNS server could not complete processing the query. A spelling error, stale negative cache or incorrect split DNS view can complicate interpretation of any negative answer.

NetAssist simulation fixtures may explicitly label a timeout or NXDOMAIN. The live hostname lookup uses getent ahosts. When that command completes without an address, the application reports no_address because the utility does not expose DNS response codes. When the subprocess deadline expires, NetAssist reports an execution error. A manual DNS-specific query against an authorized resolver is needed to distinguish protocol response codes reliably. The protocol defines response codes in [RFC 1035](https://www.rfc-editor.org/rfc/rfc1035.html).

## Comparing client and server explanations

If name resolution consistently fails for multiple approved names while other traffic succeeds, inspect the configured resolver and the relevant interface's routing. One client may have incorrect settings even while other clients using the same DNS infrastructure operate correctly. Conversely, multiple affected clients with consistent configuration can strengthen the case for an upstream resolver or shared path issue. Neither pattern establishes a cause by itself.

An authorized administrator can use resolvectl query or a DNS-specific utility such as dig, if installed, to compare the operating-system resolution path with a selected DNS server. These are additional manual tests beyond the six current NetAssist tools. Use the same name and record type when comparing responses, and respect private DNS domains. Record the observed response, server and elapsed time separately from interpretations. A likely resolver problem should lead to a targeted follow-up rather than an unsupported recommendation to change public DNS settings.
