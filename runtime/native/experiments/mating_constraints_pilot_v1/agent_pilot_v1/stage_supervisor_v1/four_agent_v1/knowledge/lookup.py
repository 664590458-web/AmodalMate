import re

IGNORED = {'a', 'b', 'the', 'and', 'or', 'with', 'without', 'for', 'from', 'to', 'of', 'in',
    'on', 'by', 'is', 'not', 'no', 'only', 'current', 'stage', 'method', 'repair', 'geometry',
    'geometric', 'candidate', 'candidates', 'supported', 'preserve', 'preserving', 'local',
    'complete', 'existing', 'known', 'new', 'requires', 'must', 'before', 'after', 'use'}
ALIASES = {
    'sphere': 'spherical', 'spheres': 'spherical', 'ball': 'spherical',
    'socket': 'cavity', 'sockets': 'cavity', 'cavities': 'cavity',
    'undersized': 'radial', 'radius': 'radial', 'radii': 'radial',
    'bottom': 'backing', 'perforation': 'breach', 'breached': 'breach',
    'overlap': 'collision', 'interference': 'collision',
    'symmetrical': 'symmetry', 'symmetric': 'symmetry',
    'duplication': 'duplicate', 'duplicated': 'duplicate',
    'rectangular': 'rectangle', 'housing': 'channel',
    'precision': 'quantization', 'export': 'quantization',
}


def tokens(text):
    return {ALIASES.get(word, word) for word in re.findall('[a-z]+', str(text).lower()) if word not in IGNORED}


def relevance(symptoms, entry):
    if not symptoms:
        return 1, 'Explicit own-stage applicability inventory'
    exact = set(symptoms).intersection(entry.get('tags', []))
    query = tokens(' '.join(symptoms))
    labels = tokens(' '.join(entry.get('tags', [])))
    prose = tokens(' '.join(str(entry.get(key, '')) for key in ('description', 'conditions', 'reminder')))
    matched = query & (labels | prose)
    score = 100 * len(exact)
    if len(matched) >= 2:
        score += 3 * len(query & labels) + len(matched)
    return score, 'Exact tags: ' + ','.join(sorted(exact)) + '; structured lexical matches: ' + ','.join(sorted(matched))
