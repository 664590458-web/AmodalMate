from io import BytesIO
import http.client
import json
import unittest
from unittest.mock import patch
from provider_route_v1 import Connection, LOCAL_ENDPOINT, Response, Session

PARAMS = dict(headers={'Authorization': 'Bearer test-only'}, json={'model':'unchanged'},
    timeout=(5,180), stream=True, allow_redirects=False)

class RouteTests(unittest.TestCase):
    def test_connects_only_to_unified_loopback_proxy(self):
        with patch('provider_route_v1.socket.create_connection') as create:
            Connection('127.0.0.1').connect()
            create.assert_called_once_with(('127.0.0.1',18746),timeout=5)
            create.return_value.settimeout.assert_called_once_with(180)

    def test_rejects_direct_public_destinations(self):
        for address in ('192.0.2.1','198.51.100.1','upstream.invalid'):
            with self.assertRaises(ValueError): Connection(address)

    def test_exactly_one_gateway_submission_and_preserved_payload(self):
        connections, posts = [], []
        class Fake:
            def __init__(self, address): connections.append(address)
            def connect(self): pass
            def request(self,*a,**kw): posts.append((a,kw))
            def getresponse(self): return type('Reply',(),dict(status=200,headers={}))()
            def close(self): pass
        session=Session(factory=Fake)
        session.post(LOCAL_ENDPOINT,**PARAMS)
        self.assertEqual(connections,['127.0.0.1'])
        self.assertEqual(len(posts),1)
        self.assertEqual(posts[0][0],('POST','/v1/responses'))
        self.assertEqual(json.loads(posts[0][1]['body']),PARAMS['json'])
        self.assertEqual(posts[0][1]['headers']['Authorization'],'Bearer test-only')
        self.assertEqual(session.route_evidence['route'],'unified_local_proxy_v1')
        self.assertNotIn('test-only',json.dumps(session.route_evidence))

    def test_gateway_down_never_bypasses_to_public_route(self):
        attempts=[]
        class Fake:
            def __init__(self,address): attempts.append(address)
            def connect(self): raise ConnectionRefusedError()
            def close(self): pass
        with self.assertRaises(ConnectionRefusedError): Session(factory=Fake).post(LOCAL_ENDPOINT,**PARAMS)
        self.assertEqual(attempts,['127.0.0.1'])

    def test_submitted_post_failure_is_not_replayed(self):
        posts=[]
        class Fake:
            def __init__(self,address): pass
            def connect(self): pass
            def request(self,*a,**kw): posts.append(a); raise ConnectionResetError()
            def close(self): pass
        with self.assertRaises(ConnectionResetError): Session(factory=Fake).post(LOCAL_ENDPOINT,**PARAMS)
        self.assertEqual(len(posts),1)

    def test_wrong_destination_rejected_before_connect(self):
        with patch('provider_route_v1.Connection') as factory:
            for url in ('https://untrusted.invalid/responses','http://127.0.0.1:18748/v1/responses'):
                with self.assertRaises(ValueError): Session(factory=factory).post(url,**PARAMS)
            factory.assert_not_called()

    def test_response_stream_preserves_event_boundaries(self):
        stream=BytesIO(b'data: first\r\n\r\ndata: second\n\n')
        stream.status,stream.headers=200,{}
        self.assertEqual(list(Response(stream,None).iter_lines()),[b'data: first',b'',b'data: second',b''])

    def test_http_failure_is_returned_to_existing_retry_policy(self):
        class Fake:
            def __init__(self,address): pass
            def connect(self): pass
            def request(self,*a,**kw): pass
            def getresponse(self):
                response=BytesIO(b'{"error":"upstream connection failed"}')
                response.status,response.headers=502,{'Content-Type':'application/json'}
                return response
            def close(self): pass
        with Session(factory=Fake).post(LOCAL_ENDPOINT,**PARAMS) as response:
            self.assertEqual(response.status_code,502)
            self.assertEqual(json.loads(b''.join(response.iter_content())),{'error':'upstream connection failed'})

if __name__=='__main__': unittest.main()
