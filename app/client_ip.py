"""Work out which client a request comes from, for rate limiting, without trusting spoofable headers.

The direct TCP peer (`request.client.host`) cannot be forged. Behind Render it is Render's internal
proxy, so every visitor would share one rate-limit bucket. Render puts Cloudflare in front of every web
service, and Cloudflare sets `True-Client-IP` to the visitor's address, overwriting any value the
visitor sent. So the client address is read from that ONE header, and only when the direct peer is a
trusted proxy. `X-Forwarded-For` is never used: the visitor can write its left-most entries.

Configuration (environment variables, read once at startup):
    TRUSTED_PROXY_CIDRS  comma-separated networks whose requests may carry the client header.
                         Empty (the default) means trust no one: the direct peer is always used.
    CLIENT_IP_HEADER     the header a trusted proxy sets to the client address (default True-Client-IP).

The Dockerfile sets TRUSTED_PROXY_CIDRS=10.0.0.0/8 for Render, whose proxy reaches the container from a
private 10.x address. See PROJECT_DOCUMENTATION.md, "Security", for the evidence and limitations.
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
                "rate-limit bucket. If it is your platform's proxy, add it to TRUSTED_PROXY_CIDRS.",
                self.header, peer_host,
            )
        # Fall back to the direct peer. Behind a proxy this is the stricter choice (one shared
        # bucket), never a way around the limit.
        if peer is not None:
            return _key(peer)
        return f"peer:{peer_host or 'unknown'}"
