import json
import socket


POLICY = 'serial_resident_v1'


def receive(connection):
    content = bytearray()
    while not content.endswith(b'\n'):
        block = connection.recv(4096)
        if not block:
            raise ConnectionError('Resident connection ended; do not replay uncertain generation')
        content.extend(block)
        if len(content) > 65536:
            raise ValueError('Oversized resident message')
    return json.loads(content)


def request(endpoint, payload, timeout=7200):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(endpoint)
        connection.sendall(json.dumps(payload).encode() + b'\n')
        return receive(connection)
