import pymupdf as fitz
import hashlib
import json
import uuid
from pathlib import Path
from document_structure import classify_pages, structure_counts

TESSDATA = Path(r'C:\Program Files\Tesseract-OCR\tessdata')
CACHE_DIR = Path(__file__).resolve().parent / 'cache' / 'pdf'
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def extract_pdf(pdf_bytes, progress=None, language='eng', dpi=200, force_ocr=False):
    # Reuse the original extraction cache; structure is computed separately.
    settings = f'v2-{language}-{dpi}-{force_ocr}'
    file_id = hashlib.sha256(pdf_bytes + settings.encode()).hexdigest()
    cache_file = CACHE_DIR / f'{file_id}.json'
    pages = None
    with fitz.open(stream=pdf_bytes, filetype='pdf') as document:
        if document.needs_pass:
            raise ValueError('Password-protected PDF is not supported.')
        metadata = {k: str(v or '') for k,v in (document.metadata or {}).items()}
        if cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding='utf-8'))
                if isinstance(cached, list) and len(cached) == len(document) and all(isinstance(p,dict) and p.get('page') == i+1 and isinstance(p.get('text'),str) and 'method' in p for i,p in enumerate(cached)):
                    pages = cached
            except (OSError, ValueError):
                pass
        if pages is None:
            pages = []
            for index, page in enumerate(document):
                text = page.get_text(sort=True).strip()
                method = 'Native'
                if force_ocr or len(text.split()) < 15 or text.count('\ufffd') > 5:
                    if not TESSDATA.exists():
                        raise RuntimeError('Tesseract language data not found.')
                    textpage = page.get_textpage_ocr(language=language,dpi=dpi,full=True,tessdata=str(TESSDATA))
                    ocr_text = page.get_text(textpage=textpage,sort=True).strip()
                    if force_ocr or len(ocr_text) > len(text):
                        text, method = ocr_text, 'OCR'
                pages.append({'page':index+1,'text':text,'method':method})
                if progress: progress(index+1,len(document),method)
            temp = cache_file.with_suffix(f'.{uuid.uuid4().hex}.tmp')
            try:
                temp.write_text(json.dumps(pages,ensure_ascii=False),encoding='utf-8')
                temp.replace(cache_file)
            finally:
                temp.unlink(missing_ok=True)
        elif progress:
            progress(len(pages),len(pages),'Loaded from cache')
    classify_pages(pages, metadata)
    for page in pages:
        page['pdf_metadata'] = metadata
    print('[DOCUMENT STRUCTURE]', structure_counts(pages))
    print('[PDF METADATA]', {k:metadata.get(k,'') for k in ('title','author','subject')})
    return pages

def create_chunks(pages, chunk_size=300, overlap=50):
    if not 0 <= overlap < chunk_size:
        raise ValueError('Invalid chunk overlap')
    chunks = []
    for page in pages:
        words = page['text'].split()
        for start in range(0,len(words),chunk_size-overlap):
            end = start+chunk_size
            chunks.append({'chunk_id':len(chunks),'page':page['page'],'text':' '.join(words[start:end]),'section_type':page.get('section_type','body'),'chapter':page.get('chapter'),'part':page.get('part'),'pdf_metadata':page.get('pdf_metadata',{})})
            if end >= len(words): break
    return chunks
