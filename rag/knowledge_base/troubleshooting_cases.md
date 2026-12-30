# Evidence-based troubleshooting cases

## Combining name resolution and reachability evidence

A useful investigation begins by identifying the symptom, the affected destination and any known working path. Suppose a user can contact an approved IP address but cannot reach a named service. First establish whether the name can be resolved and whether the DNS configuration contains usable resolver information. A positive ICMP test to an IP and a negative hostname lookup narrow the investigation toward name resolution while leaving DNS-specific firewall or path failures possible.

If lookup fails without an address, consult the resolver configuration. A missing configuration supports investigating local resolver setup. A configured resolver can still be unreachable or incorrectly forwarding queries. If the underlying observation explicitly records a DNS timeout, distinguish it from a received NXDOMAIN response. A live getent result alone cannot supply that classification. A manual authorized DNS query may be needed to identify the actual response.

State what is confirmed and what remains inferred. For instance, a recorded lookup failure and a reachable IP are observations. A client DNS misconfiguration is a possible cause requiring additional support. Avoid claiming that all Internet services work solely because one IP replied.

## Investigating a link or routing problem

A user may report that a wired machine cannot reach another device. The current interface observation can show operational state, carrier and addresses. A down link with missing carrier suggests investigation of the local connection, including cable, switch port or driver state. An enabled link with no valid address suggests investigating address assignment instead. The physical and addressing layers require different evidence.

If local communication succeeds but an approved remote destination is unreachable, inspect the routing table. A connected subnet route can preserve nearby access when a suitable route for external destinations is missing. Check whether the observed destination is covered by a specific route or an applicable default route. If a default route exists, it can still point to a gateway that is unable to forward traffic.

A negative ICMP result adds evidence but is insufficient to identify the failed component. An approved transport check can provide a useful comparison. Additional manual route selection and neighbor inspection may help determine whether the next hop is reachable. NetAssist's routing tool currently reports the main IPv4 table, so policy-based paths and IPv6 need independent consideration.

## Investigating a service and recording the conclusion

A user may be able to resolve a service hostname but fail to access an application. Test the approved TCP port and inspect the actual result. A refusal indicates that the attempted connection was rejected, which may occur due to a missing listener or an active firewall rejection. A timeout is consistent with silent filtering, loss or an unresponsive endpoint. These alternatives motivate different follow-up observations, such as authorized listener inspection or checking the chosen network path.

A successful TCP connection leaves HTTPS negotiation and application processing open to investigation. Manual application tests can reveal HTTP response status or TLS errors, but the six current NetAssist tools cannot provide those observations directly. A conclusion should identify the layer supported by the available evidence.

Record each observation with its target, mode, status and returned data. Distinguish a negative observation from execution failure, such as a permission denial or an unavailable command. If a diagnostic did not execute, avoid treating it as confirmation of a broken service. Present a likely cause only when multiple related observations support it, and identify alternative explanations and safe follow-up steps. The protocol details underlying transport and HTTP interpretations are available in [RFC 9293](https://www.rfc-editor.org/rfc/rfc9293.html) and [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html).
