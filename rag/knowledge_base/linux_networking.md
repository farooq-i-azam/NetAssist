# Linux networking utilities

## Inspecting interfaces and routes

Linux exposes interface state and addressing through iproute2. The read-only command ip address show describes interfaces, flags, operational state and assigned addresses. Its JSON form is ip -j address, used by NetAssist to obtain machine-readable evidence. An UP flag indicates administrative enablement, while LOWER_UP indicates underlying link availability when appropriate for that interface. Interpret these flags alongside the reported operational state. Virtual interfaces can have different state conventions from Ethernet devices.

The command ip route displays routing entries. The NetAssist routing operation uses ip -j route to collect the main IPv4 table. A typical entry associates a destination prefix with an output interface and sometimes a next hop. A default entry normally applies when a more specific route is absent. Multiple routing tables, policy rules and IPv6 require additional manual inspection. For a particular approved address, ip route get can show the kernel's selected path without sending an application request.

Collect interface and routing output before interpreting a connectivity failure. If a command fails, preserve the execution error instead of inventing a route or an interface state. See [ip-address(8)](https://man7.org/linux/man-pages/man8/ip-address.8.html) and [ip-route(8)](https://man7.org/linux/man-pages/man8/ip-route.8.html).

## Reachability and hostname lookup

Ping usually sends ICMP echo requests and reports replies or errors. NetAssist sends one bounded request, so the result describes a narrow test. A reply indicates that the destination responded at that moment. No reply is compatible with firewall filtering or transient loss as well as host or route failure. Check route selection and an approved service port to collect independent evidence. A socket permission failure or an unavailable ping executable means the application could not perform the check.

Linux applications often resolve names through the Name Service Switch. The command getent ahosts asks the system resolver for address information. Lookup configuration can include hosts files, DNS and other sources. NetAssist parses addresses from the output and reports no_address when getent completes without a match. The result does not identify the DNS response code. A timeout imposed on the process has a different meaning from a DNS server response.

The command resolvectl status can describe the systemd resolver's global and per-link configuration. If that operation is unavailable, NetAssist may read nameserver entries from /etc/resolv.conf. A loopback stub address in that file does not reveal the upstream DNS server. Compare resolver configuration with the hostname lookup. Consult [getent(1)](https://man7.org/linux/man-pages/man1/getent.1.html).

## Transport inspection and command boundaries

A TCP connect operation attempts to establish a connection to a specific address and port. NetAssist uses a bounded socket operation, with hostname resolution where needed. A refusal and a connection timeout are distinct transport outcomes. A refusal can indicate the absence of a listener or an active rejection. A timeout may reflect silent filtering, path failure or an unresponsive endpoint. Compare the observation with the address and route used.

Additional manual diagnostic utilities include ss -ltn for local listening TCP sockets and ss -lun for UDP listeners. These help an authorized administrator examine local service bindings. A listener bound only to loopback cannot normally receive traffic addressed to an external interface. The presence of a listener still leaves firewall policy and application health to investigate. NetAssist currently does not enumerate listening sockets or send HTTP requests.

Read-only diagnostic output is evidence to interpret. Avoid changing network settings during observation. Missing utilities, failed parsing and execution deadlines should be recorded explicitly. A command's successful execution may return an empty routing table or a negative connectivity result.
