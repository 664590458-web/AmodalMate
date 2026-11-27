import copy
import hashlib
from pathlib import Path
import time

from .diagnostic_delivery import encode, structured
from .interface_delivery import InterfaceDeliveryError
from .layout import CHECKOUT as PROJECT
from .storage import digest, object_hash, read, save


POLICY = 'assembly_request_audit_v1'


def binding(directory):
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)), directory=str(Path(directory).resolve()))


def destination(agent_directory):
    run = agent_directory.parent.parent
    spec_path = run / 'spec.json'
    spec = read(spec_path) if spec_path.exists() else {}
    record = spec.get(POLICY)
    if record is None:
        return None
    directory = Path(record['directory'])
    if record != binding(directory) or not directory.is_relative_to(PROJECT / 'work/reports'):
        raise InterfaceDeliveryError('Invalid operator request audit binding')
    if any(parent.is_symlink() for parent in (directory, *directory.parents)):
        raise InterfaceDeliveryError('Audit directory must not be symlinked')
    return directory / run.name / agent_directory.name


def capture(agent_directory, payload, index, attribution, context_audit=None):
    directory = destination(agent_directory)
    if directory is None:
        return None
    audit_payload = copy.deepcopy(payload)
    images, modules, text_bytes = [], [], 0
    for message_index, message in enumerate(audit_payload['input']):
        content = message.get('content', '')
        parts = [dict(type='input_text', text=content)] if isinstance(content, str) else content
        for part in parts:
            if part.get('type') == 'input_image':
                url = part.get('image_url', '')
                identity = hashlib.sha256(url.encode()).hexdigest()
                images.append(dict(sha256=identity, detail=part.get('detail'), encoded_bytes=len(url.encode())))
                part['image_url'] = 'operator_image_sha256:' + identity
            elif part.get('type') in ('input_text', 'text'):
                text = part.get('text', '')
                text_bytes += len(text.encode())
                parsed = structured(text)
                value = parsed[1] if parsed else None
                fields = {key: len(encode(child).encode()) for key, child in value.items()} if isinstance(value, dict) else {}
                modules.append(dict(message=message_index, role=message.get('role'), bytes=len(text.encode()), fields=fields))
    record = dict(index=index, at=time.time(), attribution=attribution, request_hash=object_hash(payload),
        payload=audit_payload, image_references=images, text_bytes=text_bytes,
        tool_schema_bytes=len(encode(payload['tools']).encode()), modules=modules,
        context_delivery=context_audit, image_bytes_not_retained=True, secrets_or_connection_headers_included=False)
    path = directory / ('request_%03d.json' % index)
    if path.exists():
        raise InterfaceDeliveryError('Refuse to overwrite a wire audit record')
    save(path, record)
    return dict(path=str(path), text_bytes=text_bytes, image_count=len(images),
                tool_schema_bytes=record['tool_schema_bytes'])


def record_usage(agent_directory, calls):
    directory = destination(agent_directory)
    if directory is not None:
        save(directory / 'api_ledger.json', calls)
