# TCP and UDP troubleshooting

## Transport protocols, ports and listening services

TCP provides a connection-oriented byte stream. A client establishes a connection with a server endpoint before exchanging application data. A port identifies the transport endpoint within an address and protocol. Port 443 commonly serves HTTPS, while port 80 commonly serves HTTP, but applications can listen on arbitrary valid ports. A port number does not verify the protocol running there.

UDP provides datagram delivery without the TCP connection establishment procedure. A UDP application may send data without receiving a reply even when the destination is operating. A TCP connect test therefore cannot establish whether a UDP service on the same port works. UDP testing needs application-specific evidence and may require different interpretation of ICMP errors. NetAssist currently checks TCP ports only.

A local service may listen on a particular interface address, on loopback or on multiple addresses. If a process listens exclusively on 127.0.0.1, other devices normally cannot reach it via the machine's external address. For an authorized local host, manual ss -ltn or ss -lun can display listening sockets. These operations are additional diagnostics beyond the current NetAssist tools. The TCP connection lifecycle is specified in [RFC 9293](https://www.rfc-editor.org/rfc/rfc9293.html).

## Connection refusal versus timeout

When a TCP client attempts a connection, an immediate refusal usually indicates an explicit rejection of the connection attempt. A host that has no listener for the selected address and port can send a reset. A firewall or intermediary can also actively reject a connection. Thus a refused connection supports the conclusion that this TCP attempt did not establish a session, but does not prove that a particular server process has stopped.

A timeout occurs when the connection attempt has not completed before the permitted wait expires. Silent firewall filtering, packet loss, routing problems, an unresponsive remote host or a heavily loaded endpoint may produce this result. A timeout gives less direct evidence about whether a listener exists. A refusal and a timeout both prevent the requested TCP connection, yet they support different follow-up investigations.

NetAssist reports successful TCP connections, refusals and timeouts as bounded diagnostic outcomes when the socket operation provides the corresponding observation. Other execution failures may appear as an error. Check the reported status and outcome before interpreting the network condition. Confirm the exact resolved destination and requested port. The tool selects the first resolved address, so another address for the hostname may behave differently.

## Comparing ICMP, TCP and application evidence

ICMP echo and TCP connection establishment test different protocol paths. A host can reject ICMP echo while accepting HTTPS connections. Filtering can also permit ICMP and deny a specific transport port. Thus neither successful nor failed ping establishes the complete availability of a remote service. A successful TCP connection provides stronger evidence about a specific transport endpoint but leaves the application protocol untested.

When an approved TCP service is unreachable, inspect route and name-resolution evidence where relevant. If TCP is refused, an authorized administrator may inspect the listener and local access policy. If a connection times out, investigate the selected route, path availability, filtering and service responsiveness. Limit checks to approved hosts and ports, and avoid scanning. For HTTPS or HTTP, subsequent manual application-level inspection can confirm TLS negotiation and server responses. A valid connection followed by an application error and a connection failure are distinct observations.
