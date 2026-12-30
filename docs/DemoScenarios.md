# NetAssist — classroom scenarios

All simulation values below are synthetic. Use documentation-only addresses, not real endpoints. The fixture backend must return observations based on tool inputs, not a prewritten final diagnosis. Scenario name and expected answer are UI/test metadata, not supplied to agent prompts. The application may expose the simulation mode to agents. Each tool result must identify simulation mode. Unrecognized targets return explicit unsupported/no fixture evidence; never use live networking as fallback.

Common targets: interface `eth0`; host `example.com` resolves to `192.0.2.25` in healthy fixture; default gateway `192.0.2.1`; local IP `192.0.2.10/24`; external test IP `198.51.100.20`; TCP service `example.com:443`. These are simulated only. In live mode targets must be approved by the user; default loopback.

| ID | Query | Key observations | Expected interpretation |
|---|---|---|---|
| healthy_network | Check whether my network can reach example.com on port 443. | Interface up, IP assigned, default route present, DNS returns address, TCP connects | TCP succeeded for the tested endpoint. TLS and HTTP remain untested. |
| dns_failure | I can ping 198.51.100.20 but example.com does not resolve. Investigate. | Interface up, route present, ping succeeds, DNS timeout, empty nameserver list | DNS resolution problem; configuration or resolver availability supported by evidence; no blanket Internet claim. |
| missing_gateway | I can reach my local gateway but not 198.51.100.20. Why? | Interface up, valid address, local gateway ping success, no default route, external ping reports no route, while the separate TCP fixture for example.com succeeds | Missing default route likely; local subnet access can remain functional. |
| disconnected_interface | My wired connection stopped working. | eth0 operationally DOWN, administrative UP, NO-CARRIER, no assigned address, no default route, connectivity unavailable | Interface/link issue; physical cause not proven; inspect cable/link and interface status. |
| service_unavailable | example.com resolves but its HTTPS service is not reachable. | Interface up, DNS succeeds, host ping succeeds, TCP 443 refused | Port/service refusal; possible no listener or active reject; cannot prove remote service status solely from client. |

Each fixture supplies separate observations. A negative result can be a successful tool execution. The missing gateway example illustrates why route configuration alone cannot establish reachability for every destination. The disconnected case provides a carrier flag rather than a standalone carrier measurement.

```bash
.venv/bin/python -m cli diagnostics check_tcp_port --scenario healthy_network --host example.com --port 443
.venv/bin/python -m cli diagnostics resolve_hostname --scenario dns_failure --host example.com
.venv/bin/python -m cli diagnostics get_routing_table --scenario missing_gateway
.venv/bin/python -m cli diagnostics get_network_interfaces --scenario disconnected_interface
.venv/bin/python -m cli diagnostics check_tcp_port --scenario service_unavailable --host example.com --port 443
```

Compare these fixture readings with [saved workflows](../teaching/demo-results/README.md). Each command selects its fixture by name. The default route is absent only in the observed table. A timeout differs from NXDOMAIN. A refused connection cannot establish the identity of the rejecting device.
