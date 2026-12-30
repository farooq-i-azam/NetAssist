# Networking fundamentals

## Addressing and subnet membership

An IP address identifies a network-layer endpoint. An interface may have multiple IPv4 and IPv6 addresses, each with a prefix length and scope. An address alone does not show which destinations are directly reachable. The prefix defines the network portion of the address. For instance, 192.0.2.10/24 belongs to 192.0.2.0/24, whose IPv4 subnet mask is 255.255.255.0. A peer at 192.0.2.25 is within that prefix. A peer at 198.51.100.20 belongs to a different network. These addresses are reserved for documentation.

The operating system normally installs a connected route for an assigned subnet. Sending traffic to a nearby peer consequently requires local link delivery, while sending traffic to a different network usually requires forwarding through a router. Exceptions include point-to-point links, tunnels and explicitly installed routes. Two devices connected to the same switch can still fail to communicate because their addressing, virtual LAN membership or security policy differs. Compare the configured prefix with the route table before assuming that the cable or the remote machine is faulty.

The NetAssist interface observation includes addressing information. Interpret each address together with its interface and scope rather than treating any nonempty list of addresses as proof that ordinary external connectivity works.

## Interface state and address assignment

An interface represents a physical or virtual attachment. Administrative state indicates whether the operating system has enabled it. Operational state and carrier give further information about whether the underlying link is usable. A wired interface with NO-CARRIER or an operational DOWN state may have a disconnected cable, a disabled switch port or a driver issue. The evidence describes the link condition without establishing the physical cause.

An enabled interface with carrier can have no usable IPv4 address. This points toward a separate addressing problem, such as unsuccessful DHCP negotiation or missing static configuration. Check interface addresses and routing information together. A link-local address might permit restricted local communication but may be unsuitable for reaching remote networks. A device may also have functional IPv6 connectivity even when IPv4 addressing is absent. Additional manual inspection of DHCP or network-manager status may help locate the cause, subject to local authorization.

A loopback interface allows the operating system to communicate with itself. IPv4 loopback commonly uses 127.0.0.1 and IPv6 uses ::1. A successful test against loopback establishes that a local path or service is responding. It does not exercise a wired adapter, wireless association or upstream gateway. Consult the Linux [ip-address manual](https://man7.org/linux/man-pages/man8/ip-address.8.html) for address inspection fields.

## Connectivity observations and their scope

A default gateway provides a next hop for destinations that lack a more specific route. Local devices may remain reachable even if the gateway or the default route is missing. Inspect routing before drawing conclusions about Internet access. A configured gateway may still fail because of link-layer problems, forwarding restrictions or upstream failures.

A successful ICMP echo reply provides evidence that the tested destination responded to that probe. A failed ping can reflect ICMP filtering, rate limiting, an unreachable path or a host that is unavailable. A TCP service on the same host may continue accepting connections. Compare one approved TCP port with the ICMP observation when the service is relevant. Name resolution and HTTP availability require separate evidence.

NetAssist distinguishes a negative observation, such as no echo reply, from failure to execute a probe, such as a missing command or an expired execution deadline. Interpret the result status, the target and the mode together. Simulation describes synthetic observations. Live observations apply to the actual path and instant tested.
