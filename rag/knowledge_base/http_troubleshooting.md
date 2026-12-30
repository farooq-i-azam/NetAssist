# HTTP and HTTPS troubleshooting

## From name resolution to an HTTP exchange

A typical request to an HTTPS URL begins by resolving the hostname. The client then reaches an address using a transport protocol. For ordinary HTTP/1.1 and HTTP/2 over TCP, it establishes a TCP connection and negotiates TLS for HTTPS, followed by HTTP request and response messages. HTTP/3 uses QUIC over UDP and requires a different transport check. Each step can fail independently.

If a hostname does not resolve, a client may never attempt a connection. A name that resolves successfully can still point to an unreachable address or a service that refuses a TCP connection. If a TCP connection to port 443 succeeds, a transport session has been established with an endpoint at that address. The result provides no evidence that the server speaks the expected HTTP protocol or can serve the requested page.

NetAssist provides hostname resolution and bounded TCP checks. It currently has no HTTP request or TLS inspection tool. The use of a documentation-only address in an example does not authorize a live request. Any subsequent application test should be performed manually against an approved service.

## TLS and application-layer failures

TLS protects the confidentiality and integrity of HTTPS communication and can authenticate the server. A TLS handshake may fail after TCP succeeds. Possible causes include an expired or untrusted certificate, a mismatch between the hostname and certificate identity, incompatible protocol settings or a server requiring client authentication. The client can also reject an otherwise working service if its trust configuration or system clock is incorrect.

A connection to an IP address may fail a hostname identity check even when the same server works using the correct URL. Many servers use the requested hostname to select a virtual host or certificate. Therefore testing a raw IP and testing a hostname can produce different application results. A successful transport connection leaves these details unresolved.

Once HTTP communication begins, the server can return a response that communicates application-level semantics. A 404 response means the server did not find an appropriate resource for the request or chose not to disclose it. A 503 response may indicate temporary unavailability. Authentication and authorization requirements can also prevent access while the server and transport remain usable. Inspect the specific URL and status code rather than assuming that all errors indicate a network outage. HTTP semantics are documented in [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html).

## Investigating service availability using independent observations

When a website fails to open but its port accepts a TCP connection, consider TLS negotiation, HTTP routing, application processing, proxy behavior and access control as possible sources of failure. Compare the browser's visible error with the address reached by the transport check. A load balancer may accept connections while a backend application is unhealthy. A successful TCP result can therefore coexist with a service error.

An additional manual check using an approved HTTP client, such as curl with a bounded timeout, can gather application response metadata. An authorized TLS diagnostic utility can inspect certificate and handshake details. These checks are outside the current NetAssist tool set. Do not disable certificate verification or send credentials to an unknown endpoint as part of routine diagnosis.

Record the last stage with positive evidence and the next observed failure. A successful DNS result, successful TCP connection and TLS certificate error suggest investigation of HTTPS configuration, while a refused TCP connection calls for transport investigation first. Preserve uncertainty when application-layer evidence is unavailable.
