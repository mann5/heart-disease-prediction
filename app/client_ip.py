"""Work out which client a request comes from, for rate limiting, without trusting spoofable headers.

The direct TCP peer (`request.client.host`) cannot be forged, so it is the default key. Behind a
reverse proxy it is the proxy, so all visitors share that proxy's bucket: stricter, never bypassable.
If a proxy is known to set one header to the visitor's address and to overwrite any value the visitor
sent, list the proxy's networks in TRUSTED_PROXY_CIDRS; the client address is then read from that ONE
header, and only when the direct peer is in those networks. `X-Forwarded-For` is never used: the
visitor can write its left-most entries.

Configuration (environment variables, read once at startup):
    TRUSTED_PROXY_CIDRS  comma-separated networks whose requests may carry the client header.
                         Empty (the default) means trust no one: the direct peer is always used.
    CLIENT_IP_HEADER     the header a trusted proxy sets to the client address (default True-Client-IP).

The Dockerfile trusts no proxy: Render documents neither its proxy addresses nor a client-IP header.
See PROJECT_DOCUMENTATION.md, "Client identification", for what to confirm before enabling it.
"""
import ipaddress
import logging
import os

logger = logging.getLogger("cardiorisk.client_ip")

IPV6_PREFIX = 64  # one IPv6 user usually controls a whole /64, so count it as one client


def parse_networks(value: str | None) -> tuple:
    """Parse "10.0.0.0/8, 192.168.0.0/16" into networks. Invalid entries raise ValueError at startup."""
    if not value or not value.strip():
        return ()
    return tuple(ipaddress.ip_network(part.strip(), strict=False) for part in value.split(",") if part.strip())


def _parse_ip(value: str | None):
    """A single, well-formed IP address, or None. Lists, ports, brackets and junk are rejected."""
    if not value:
        return None
    try:
        return ipaddress.ip_address(value.strip())
    except ValueError:
        return None


def _key(ip) -> str:
    """Rate-limit key for an address: IPv4 as is, IPv6 by its /64 network."""
    if ip.version == 6:
        if ip.ipv4_mapped:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network(f"{ip}/{IPV6_PREFIX}", strict=False))
    return str(ip)


class ClientIdentifier:
    def __init__(self, trusted_networks=None, header: str | None = None):
        if trusted_networks is None:
            trusted_networks = parse_networks(os.getenv("TRUSTED_PROXY_CIDRS", ""))
        self.trusted_networks = tuple(trusted_networks)
        self.header = (header or os.getenv("CLIENT_IP_HEADER", "True-Client-IP")).lower()
        self._warned_untrusted = False

    def is_trusted(self, peer) -> bool:
        if peer is None:
            return False
        if peer.version == 6 and peer.ipv4_mapped:
            peer = peer.ipv4_mapped
        return any(peer in net for net in self.trusted_networks)

    def identify(self, peer_host: str | None, headers) -> str:
        """Rate-limit key for a request, given the direct peer address and the request headers."""
        peer = _parse_ip(peer_host)
        if self.is_trusted(peer):
            values = headers.getlist(self.header) if hasattr(headers, "getlist") else [headers.get(self.header)]
            values = [v for v in values if v is not None]
            # Exactly one well-formed address; a missing, repeated or malformed header is not used.
            client = _parse_ip(values[0]) if len(values) == 1 else None
            if client is not None:
                return _key(client)
        elif not self._warned_untrusted and headers.get(self.header) is not None:
            # Logged once, so a wrong TRUSTED_PROXY_CIDRS shows up in the platform logs.
            self._warned_untrusted = True
            logger.warning(
                "Ignoring %s from untrusted peer %s; all clients behind that peer share one "
                "rate-limit bucket. Add a proxy to TRUSTED_PROXY_CIDRS only after confirming "
                "that it overwrites this header.",
                self.header, peer_host,
            )
        # Fall back to the direct peer. Behind a proxy this is the stricter choice (one shared
        # bucket), never a way around the limit.
        if peer is not None:
            return _key(peer)
        return f"peer:{peer_host or 'unknown'}"
