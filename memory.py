"""Bounded, session-local conversational context; never a factual source."""
import re

FOLLOWUP = re.compile(r"\b(he|she|him|her|his|they|them|their|it|its|that|those|this|former|latter)\b|^(?:and\b|what about\b|why[?.! ]*$|how[?.! ]*$|tell me more\b|explain further\b|continue\b)", re.I)

def prepare_context(question, history, tokenizer, count_tokens, max_tokens=450):
    if not history or not FOLLOWUP.search(question.strip()):
        return question, ""
    # Use only completed user/assistant pairs, at most two recent turns.
    pairs = []
    pending = None
    for message in history:
        if message.get("role") == "user":
            pending = str(message.get("content", ""))
        elif message.get("role") == "assistant" and pending is not None:
            pairs.append((pending, str(message.get("content", ""))))
            pending = None
    lines = []
    for user, answer in reversed(pairs[-2:]):
        answer = re.split(r"\*\*Citation warning:|\*\*Completion warning:", answer)[0]
        answer = re.sub(r"\[(?:PDF Page\s+\d+|E\d+)\]", "", answer, flags=re.I)
        block = "Earlier question: " + user[:600] + "\nEarlier answer (unverified): " + answer[:1000]
        while block and count_tokens("\n".join([block] + lines), tokenizer) > max_tokens:
            block = block[:max(0, len(block)-80)]
        if block:
            lines.insert(0, block)
    context = "\n".join(lines)
    if not context:
        return question, ""
    # Most recent turn supplies retrieval terms; current question stays primary.
    last_user, last_answer = pairs[-1]
    hint = re.sub(r"\[(?:PDF Page\s+\d+|E\d+)\]", "", last_answer, flags=re.I)
    search = question + "\nRelated earlier question: " + last_user[:350] + "\nRelated topic: " + hint[:350]
    return search, context
