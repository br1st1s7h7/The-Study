from pathlib import Path
from collections import Counter
from pdf_processor import extract_pdf, create_chunks

if __name__ == '__main__':
    path = Path(input('Enter PDF path: ').strip().strip('"'))
    pages = extract_pdf(path.read_bytes())
    print('\nPAGE CLASSIFICATION REPORT')
    for p in pages:
        print(f"Page {p['page']:4} | {p['section_type']:18} | {p['structure_reason']} | {p['text'][:90].replace(chr(10),' ')}")
    print('\nPage counts:', dict(Counter(p['section_type'] for p in pages)))
    print('Chunk counts:', dict(Counter(c['section_type'] for c in create_chunks(pages))))
    print('\nOpening pages:')
    for p in pages[:5]:
        print(f"Page {p['page']}: {p['text'][:500]}")
