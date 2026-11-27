import json

from agent_transport_v1 import response_metadata
from common import read, save
from provider_route_v1 import Session
from stream_diagnostics_v1 import StreamTrace, TracedResponse


def session_class(controller, report):
    class ObservedSession(Session):
        def post(self, url, **kwargs):
            self.trace = StreamTrace()
            self.role = controller.state.role()
            ledger = read(controller.state.directory / 'agents' / self.role / 'api_ledger.json')
            self.index = ledger[-1]['index']
            try:
                response = super().post(url, **kwargs)
            except Exception as error:
                self.record(error)
                raise
            metadata = response_metadata(response) if response.status_code == 200 else dict(
                http_status=response.status_code, content_type=response.headers.get('Content-Type', '')[:100])
            self.trace.data.update(metadata, headers_seconds=self.trace.elapsed())
            session = self

            class ObservedResponse(TracedResponse):
                def iter_lines(self, chunk_size=256):
                    yield from self.trace.observe(super().iter_lines(chunk_size))

                def __exit__(self, error_type, error, traceback):
                    try:
                        return super().__exit__(error_type, error, traceback)
                    finally:
                        session.record(error)

            return ObservedResponse(response, self.trace)

        def record(self, error):
            result = self.trace.finish(error)
            save(report / 'transport' / ('%s_%03d.json' % (self.role, self.index)),
                dict(role=self.role, request_index=self.index, route_evidence=self.route_evidence,
                     stream=result, observational_only=True))
            print(json.dumps(dict(event='model_stream', role=self.role, request_index=self.index,
                outcome=result['outcome'], seconds=result['elapsed_seconds']), ensure_ascii=False), flush=True)

    return ObservedSession
