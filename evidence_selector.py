"""Lightweight evidence ranking heuristics, not factual verification."""
import re

def substantive(text):
    return len(text.split()) >= 35

def example_bonus(text):
    patterns = [r'\bfor (?:example|instance)\b', r'\b(?:imagine|suppose|consider)\b', r'\b(?:experiment|researchers|study|participants)\b', r'\b(?:he|she|they) (?:began|decided|started|wanted|would|used)\b', r'\b(?:in|during) (?:19|20)\d{2}\b']
    return min(.35, .10 * sum(bool(re.search(p,text,re.I)) for p in patterns)) - (.25 if re.search(r'chapter summary',text,re.I) else 0)

def balance(groups, overview):
    result=[]; seen=set()
    for rank in range(max(map(len,groups),default=0)):
        for group in groups:
            if rank < len(group):
                item=group[rank]
                if item['index'] not in seen:
                    result.append(item); seen.add(item['index'])
    for item in overview[:2]:
        if item['index'] not in seen:
            result.append(item); seen.add(item['index'])
    return result
