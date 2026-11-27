"""Controller-only configuration. Never infer an endpoint or key from a home directory."""
import json
import os
from urllib.parse import urlsplit

from agent_transport_v1 import ConnectionFailure


def connection():
    base = os.environ.get('AMODAL_MATE_BASE_URL', '').rstrip('/')
    key = os.environ.get('AMODAL_MATE_API_KEY', '')
    url = urlsplit(base)
    if (not url.hostname or url.username is not None or url.password is not None
            or '?' in base or '#' in base or '\\' in base
            or any(c.isspace() or not c.isprintable() for c in base)
            or not (url.scheme == 'https' or url.scheme == 'http'
                    and url.hostname in {'localhost', '127.0.0.1', '::1'})):
        raise ValueError('Set AMODAL_MATE_BASE_URL to an HTTPS API base (HTTP only for loopback).')
    if not key or any(not 33 <= ord(c) <= 126 for c in key):
        raise ValueError('Set AMODAL_MATE_API_KEY in the controller environment.')
    return base, key


def parse_events(lines):
    data, size = [], 0
    for line in lines:
        size += len(line)
        if size > 2 * 1024 * 1024:
            raise ConnectionFailure('Stream size budget exceeded')
        if line.startswith(b'data:'):
            data.append(line[5:].strip())
        elif not line and data:
            encoded = b'\n'.join(data)
            data = []
            if encoded == b'[DONE]':
                break
            event = json.loads(encoded)
            if event.get('type') == 'response.completed':
                return event['response']
            if event.get('type') in ('error', 'response.failed', 'response.incomplete'):
                raise ConnectionFailure('Remote stream did not complete successfully')
    raise ConnectionFailure('No completed response event; partial tool calls are not executable')
