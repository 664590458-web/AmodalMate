import http.client
import json
import socket

HOST = 'upstream.invalid'
LOCAL_HOST = '127.0.0.1'
LOCAL_PORT = 18746
LOCAL_ENDPOINT = 'http://127.0.0.1:18746/v1/responses'


class Connection(http.client.HTTPConnection):
    def __init__(self, address):
        if address != LOCAL_HOST:
            raise ValueError('Pipeline transport is restricted to the unified loopback proxy')
        super().__init__(LOCAL_HOST, LOCAL_PORT, timeout=5)

    def connect(self):
        self.sock = socket.create_connection((LOCAL_HOST, LOCAL_PORT), timeout=5)
        self.sock.settimeout(180)


class Response:
    def __init__(self, response, connection):
        self.response, self.connection = response, connection
        self.status_code, self.headers = response.status, response.headers

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.response.close()
        self.connection.close()

    def iter_content(self, chunk_size=1024):
        while True:
            chunk = self.response.read1(chunk_size)
            if not chunk:
                break
            yield chunk

    def iter_lines(self, chunk_size=256):
        pending = b''
        for chunk in self.iter_content(max(chunk_size, 16384)):
            pending += chunk
            if len(pending) > 2 * 1024 ** 2:
                raise ValueError('Response line exceeds stream budget')
            while b'\n' in pending:
                line, pending = pending.split(b'\n', 1)
                yield line.rstrip(b'\r')
        if pending:
            yield pending.rstrip(b'\r')


class Session:
    def __init__(self, factory=Connection):
        self.factory = factory
        self.connection = None
        self.route_evidence = dict(route='unified_local_proxy_v1',
            endpoint=LOCAL_ENDPOINT, host=HOST,
            upstream_tls_owner='codex-api-route.service',
            connect_timeout_seconds=5, connection_attempts=[], gateway_POSTs=0)

    def post(self, url, *, headers, json, timeout, stream, allow_redirects):
        if url != LOCAL_ENDPOINT or allow_redirects or not stream:
            raise ValueError('Only the configured unified proxy Responses endpoint is allowed')
        connection = self.factory(LOCAL_HOST)
        try:
            connection.connect()
        except (OSError, http.client.HTTPException) as error:
            connection.close()
            self.route_evidence['connection_attempts'].append(dict(
                address=LOCAL_HOST, port=LOCAL_PORT, connected=False,
                error=type(error).__name__))
            raise
        self.connection = connection
        self.route_evidence['connection_attempts'].append(dict(
            address=LOCAL_HOST, port=LOCAL_PORT, connected=True))
        body = encode(json)
        forwarded = {'Authorization': headers['Authorization'],
            'Content-Type': 'application/json', 'Host': LOCAL_HOST + ':' + str(LOCAL_PORT),
            'Connection': 'close', 'Content-Length': str(len(body))}
        # One submission only. The proxy chooses a route before upstream submission.
        # A submitted request or partial stream is never replayed here.
        self.route_evidence['gateway_POSTs'] = 1
        self.connection.request('POST', '/v1/responses', body=body, headers=forwarded)
        return Response(self.connection.getresponse(), self.connection)

    def close(self):
        if self.connection is not None:
            self.connection.close()


def encode(payload):
    return json.dumps(payload).encode()
