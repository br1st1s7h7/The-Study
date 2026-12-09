import re

def allocate_output(question, base, concepts=0):
    if re.search(r'\d+\s*[- ]?\s*words?\b', question, re.I):
        return base
    examples = bool(re.search(r'\b(example|examples|illustrate|illustration)\b', question, re.I))
    return min(1800, max(base, 200 + concepts * (250 if examples else 150))) if concepts else base

def completion_warning(metadata):
    if metadata.get('done_reason') == 'length':
        return '\n\n**Incomplete answer:** The model reached its generation limit. Ask for the remaining items separately.'
    return ''
