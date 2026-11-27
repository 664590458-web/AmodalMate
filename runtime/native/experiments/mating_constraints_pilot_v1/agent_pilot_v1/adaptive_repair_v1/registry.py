import re

from common import ROOT, digest, read, save


def entries():
    result = []
    for path in sorted((ROOT/'methods').glob('*/record.json')):
        promotion = path.with_name('promotion.json')
        result.append(read(promotion) if promotion.exists() else read(path))
    return result


def record(attempt, proposal):
    identifier = proposal['method_id']
    if not re.fullmatch('[a-zA-Z0-9_-]{1,64}', identifier):
        raise ValueError('Invalid method identifier')
    code_hash = digest(attempt/'program.py')
    destination = ROOT/'methods'/(identifier+'_'+code_hash[:12])
    if destination.exists():
        return read(destination/'record.json')
    validation_path = attempt/'validation.json'
    validation = read(validation_path) if validation_path.exists() else {}
    assembly_path = attempt/'assembly/result.json'
    assembly = read(assembly_path) if assembly_path.exists() else {}
    evidence = {}
    controls = ('positive_repair', 'true_cavity_preserved', 'valid_bore_preserved', 'outside_ROI_preserved', 'old_003', 'old_004')
    eligible = (validation.get('status') == 'local_support_passed_exploratory' and assembly.get('static_pass') is True
                and all(evidence.get(name) is True for name in controls))
    status = 'conditional_reusable' if eligible else 'provisional_not_automatic'
    destination.mkdir(parents=True)
    (destination/'program.py').write_bytes((attempt/'program.py').read_bytes())
    result = dict(method_id=identifier, status=status, code_sha256=code_hash, source_attempt=str(attempt),
        conditions=proposal['conditions'], contraindications=proposal['contraindications'], rationale=proposal['rationale'],
        validation_status=validation.get('status', 'not_validated'), static_pass=assembly.get('static_pass', False),
        required_controls=list(controls), regression_results=evidence,
        automatic_reuse_allowed=eligible, GT_used=False)
    save(destination/'record.json', result)
    (destination/'README.md').write_text('# '+identifier+'\n\n状态：'+status+'。\n\n'+proposal['rationale']+
        '\n\n适用条件：'+proposal['conditions']+'\n\n禁用条件：'+proposal['contraindications']+
        '\n\n没有通过固定验收和独立回归，不得当作成熟修复方法自动复用。\n')
    return result


def promote(attempt):
    proposal = read(attempt/'proposal.json')
    entry = record(attempt, proposal)
    report_path = attempt/'controls/report.json'
    report = read(report_path)
    if report['code_sha256'] != digest(attempt/'program.py'):
        raise ValueError('Control report code mismatch')
    for name, checksum in report['artifacts'].items():
        if digest(name) != checksum:
            raise ValueError('Control artifact changed')
    assembly = read(attempt/'assembly/result.json')
    validation = read(attempt/'validation.json')
    eligible = (assembly.get('static_pass') is True and validation['status'] == 'local_support_passed_exploratory'
                and all(report['results'].get(name) is True for name in entry['required_controls']))
    entry.update(status='conditional_reusable' if eligible else 'validated_attempt_not_general_method',
        automatic_reuse_allowed=eligible, regression_results=report['results'], static_pass=assembly.get('static_pass',False),
        validation_status=validation['status'], trusted_report_sha256=digest(report_path))
    destination = ROOT/'methods'/(proposal['method_id']+'_'+entry['code_sha256'][:12])
    save(destination/'promotion.json', entry)
    return entry
