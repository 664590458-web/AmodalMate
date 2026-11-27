import json
import sys

from paths import AGENT, object_hash, read, save
from policy import exceeded

sys.path.insert(0,str(AGENT))
from codex_transport import LOCAL_BASE, ConnectionFailure, parse_events, read_codex_connection
import requests


class Transport:
    def __init__(self,directory,max_requests=32,max_known_tokens=200000,soft_limits=None):
        self.directory=directory
        self.max_requests=max_requests
        self.max_known_tokens=max_known_tokens
        self.soft_limits = soft_limits or {}
        self.calls=read(directory/'api_ledger.json') if (directory/'api_ledger.json').exists() else []

    def request(self,items,tools):
        if exceeded(len(self.calls), self.max_requests) or exceeded(sum(row.get('usage',{}).get('total_tokens',0) for row in self.calls), self.max_known_tokens):
            raise ConnectionFailure('Persistent request/token budget reached')
        payload=dict(model='gpt-6-astra',input=items,tools=tools,parallel_tool_calls=False,
                     max_output_tokens=2048,store=False,stream=True)
        if len(json.dumps(payload).encode())>4*1024**2:
            raise ValueError('Compact review input budget exceeded')
        row=dict(index=len(self.calls)+1,status='reserved',request_hash=object_hash(payload),automatic_retries=0)
        self.calls.append(row);save(self.directory/'api_ledger.json',self.calls,replace=True)
        session=requests.Session();session.trust_env=False
        try:
            key=read_codex_connection()
            with session.post(LOCAL_BASE+'/responses',headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},
                json=payload,timeout=(5,180),stream=True,allow_redirects=False) as response:
                row['http_status']=response.status_code
                if response.status_code!=200:
                    raise ConnectionFailure('Response HTTP '+str(response.status_code))
                if 'text/event-stream' not in response.headers.get('Content-Type',''):
                    raise ConnectionFailure('Expected verified streaming transport')
                body=parse_events(response.iter_lines(chunk_size=256))
            body=json.loads(json.dumps(body).replace(key,'[REDACTED]'))
            if body.get('status')!='completed' or not isinstance(body.get('output'),list):
                raise ConnectionFailure('Incomplete response is not executable')
            row.update(status='completed',reported_model=body.get('model'),usage={name:value for name,value in (body.get('usage') or {}).items()
                if name in ('input_tokens','output_tokens','total_tokens') and type(value) is int and value>=0})
            for name in ('input_tokens_details', 'output_tokens_details'):
                details = (body.get('usage') or {}).get(name)
                if isinstance(details, dict):
                    row['usage'][name] = {key: value for key, value in details.items() if type(value) is int and value >= 0}
            save(self.directory/('response_%03d.json'%row['index']),body)
            return body
        except Exception as error:
            row.update(status='failed',error_class=type(error).__name__)
            raise ConnectionFailure('Model request stopped; sanitized ledger saved, no automatic retry') from None
        finally:
            session.close();save(self.directory/'api_ledger.json',self.calls,replace=True)
            if self.soft_limits:
                known = sum(item.get('usage', {}).get('total_tokens', 0) for item in self.calls)
                usage = dict(model_requests=len(self.calls), known_tokens=known,
                    calls_without_reported_usage=sum('usage' not in item for item in self.calls),
                    reported_cached_input_tokens=sum(item.get('usage', {}).get('input_tokens_details', {}).get('cached_tokens', 0) for item in self.calls),
                    cached_usage_missing_calls=sum('cached_tokens' not in item.get('usage', {}).get('input_tokens_details', {}) for item in self.calls),
                    scope='external_agent_only; main-session tokens must be accounted separately',
                    soft_limits=self.soft_limits, warning_not_stop=True,
                    warnings=[key for key, value in dict(model_requests=len(self.calls), known_tokens=known).items()
                              if exceeded(value, self.soft_limits.get(key))])
                save(self.directory/'resource_usage.json', usage, replace=True)
