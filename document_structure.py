"""Heuristic document structure detection; no model calls."""
import re
from collections import Counter

HEADINGS = {'index':'index','subject index':'index','name index':'index','contents':'toc','table of contents':'toc','bibliography':'references','references':'references','works cited':'references','notes':'notes','glossary':'glossary','acknowledgments':'acknowledgments','acknowledgements':'acknowledgments','preface':'preface','introduction':'introduction','conclusion':'conclusion','copyright':'copyright','appendix':'appendix','appendices':'appendix','about the author':'author_bio','about the authors':'author_bio'}
BACK = {'index','references','notes','glossary','author_bio','footnotes'}

def classify_pages(pages, metadata=None):
    active, chapter, part = 'body', None, None
    for i, page in enumerate(pages):
        text = page['text']
        lines = [re.sub(r'\s+', ' ', x.strip()) for x in text.splitlines() if x.strip()]
        head = [x.lower().strip(' :') for x in lines[:5]]
        heading = next((HEADINGS[x] for x in head if x in HEADINGS), None)
        top = ' '.join(lines[:4])
        part_match = re.match(r'^(?:the\s+)?(?:\d+(?:st|nd|rd|th)\s+law|part\s+(?:\d+|[ivxlcdm]+))\b', top, re.I)
        chapter_match = re.match(r'^(?:chapter\s+(?:\d+|[ivxlcdm]+)\b|\d{1,2}\s+[A-Z][a-z])', top, re.I)
        # Standalone chapter numbers are common in books; avoid numbered lists.
        if lines and re.fullmatch(r'\d{1,2}', lines[0]) and len(lines)>1 and 3 <= len(lines[1]) <= 120:
            chapter_match = True
        ranges = len(re.findall(r'\b\d{1,4}\s*[–-]\s*\d{1,4}\b', text))
        numbered = sum(bool(re.search(r'\b\d{1,4}\s*$', x)) for x in lines)
        late = i >= len(pages)*.65
        reason = 'section continuation'
        if not lines:
            kind, reason = 'blank','empty text'
        elif active in BACK and text.lstrip().startswith('*'):
            kind = active = 'footnotes'; reason = 'footnote marker'
        elif heading and (active not in BACK or heading in BACK or heading == 'appendix'):
            kind = active = heading; chapter = None; part = None; reason = 'explicit heading'
        elif active in {'notes','references'}:
            kind = active; reason = 'reference continuation'
        elif late and ranges >= 5 and (numbered >= 4 or ranges >= 10):
            kind = active = 'index'; chapter = None; reason = 'dense page-number ranges'
        elif active in BACK:
            kind = active; reason = 'back matter continuation'
        elif i < 8 and re.search(r'copyright\s*©|©\s*\d{4}|all rights reserved|\bISBN\b', text,re.I):
            kind, reason = 'copyright','publication markers'
        elif i < 3 and active == 'body' and len(text.split()) < 100:
            kind, reason = 'front_matter','short opening page'
        elif active == 'toc' and (numbered >= 3 or re.search(r'\.{3,}',text) or (len(text.split()) < 180 and not heading)):
            kind, reason = 'toc','contents continuation'
        elif part_match or (active == "introduction" and len(text.split()) < 35 and lines[0].isupper() and len(lines[0].split()) >= 2):
            kind = active = 'body'; part = top[:160]; chapter = None; reason = 'part heading'
        elif chapter_match:
            kind = active = 'body'; chapter = top[:160]; reason = 'chapter heading'
        else:
            if active in {'toc','copyright','front_matter'}: active = 'body'
            kind = active
        page.update(section_type=kind, chapter=chapter if kind=='body' else None, part=part if kind=='body' else None, structure_reason=reason)
    return pages

def structure_counts(pages):
    return dict(Counter(p['section_type'] for p in pages))
