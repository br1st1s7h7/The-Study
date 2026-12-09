"""Map evidence IDs to pages; membership checks do not establish factual support."""
import re

def map_citations(answer, selected):
    mapping = {f'E{i:02d}': item['page'] for i, item in enumerate(selected, 1)}
    used = set()
    invalid = set()
    def replace(match):
        key = match.group(1).upper()
        if key not in mapping:
            invalid.add(key)
            return '[Unverified evidence]'
        used.add(key)
        return f'[PDF Page {mapping[key]}]'
    # Raw page references bypass the evidence-ID protocol.
    raw = re.findall(r'\[PDF Page\s+(\d+)\]', answer, re.I)
    answer = re.sub(r'\[PDF Page\s+\d+\]', '[Unverified page reference]', answer, flags=re.I)
    answer = re.sub(r'\[(E\d+)\]', replace, answer, flags=re.I)
    report = {'used': sorted(used), 'invalid': sorted(invalid), 'raw_pages': raw, 'missing': not used}
    print('[CITATION CHECK]', report)
    if invalid or raw or not used:
        answer += '\n\n**Citation warning:** Some or all references could not be mapped to retrieved evidence IDs.'
    return answer
