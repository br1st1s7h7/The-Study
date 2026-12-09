"""Deterministic, document-aware query planning; no extra LLM calls."""
import re


def plan_queries(question, chunks):
    # Match enumerated part headings to the topic in the question.
    if not re.search(r'\b(each|every|examples?|compare|difference between|all)\b', question, re.I):
        return []
    q = question.lower()
    groups = {}
    for i, chunk in enumerate(chunks):
        part = chunk.get('part')
        if part and chunk.get('section_type') == 'body':
            groups.setdefault(part, []).append(i)
    families = {}
    for heading, indices in groups.items():
        m = re.match(r'^(?:the\s+)?\d+(?:st|nd|rd|th)?\s+([a-z]+)\b', heading, re.I)
        if m and re.search(r'\b'+re.escape(m[1].lower())+r's?\b', q):
            families.setdefault(m[1].lower(), []).append((heading, indices))
    for family in families.values():
        if 2 <= len(family) <= 6:
            return [(f'{heading}: explanation and concrete example described in the text', set(indices)) for heading, indices in family]
    # Explicitly named concepts in comparison questions.
    m = re.search(r'\b(?:compare|difference between)\s+(.+?)\s+(?:and|versus|vs\.?)\s+(.+?)[?.!]*$', question, re.I)
    if m:
        return [(m[1], None), (m[2], None)]
    return []


def evidence_queries(concept):
    topic = concept.split(": explanation and concrete example", 1)[0]
    return (topic + ": definition principle explanation", topic + ": specific real story case study practical demonstration example")
