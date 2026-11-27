from pathlib import Path


def process_identity(pid):
    try:
        fields = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=int(pid), group=int(fields[2]), state=fields[0], ticks=fields[19])
    except (OSError, ValueError, IndexError):
        return None


def same_process(record):
    if not record:
        return False
    actual = process_identity(record['pid'])
    return bool(actual and actual['ticks'] == record['ticks'] and actual['state'] not in ('Z', 'X'))
