
import pymupdf as fitz

doc = fitz.open()
page = doc.new_page()

page.insert_text(
    (50, 100),
    "AI Book Chatbot OCR Test",
    fontsize=24
)

# Convert text page into an image
pix = page.get_pixmap(dpi=200)

# Create an image-only PDF
scanned_doc = fitz.open()
scanned_page = scanned_doc.new_page()

scanned_page.insert_image(
    scanned_page.rect,
    pixmap=pix
)

# Perform OCR
textpage = scanned_page.get_textpage_ocr(
    language="eng",
    dpi=200,
    full=True,
    tessdata=r"C:\Program Files\Tesseract-OCR\tessdata"
)

text = scanned_page.get_text(textpage=textpage)

print("Extracted text:", text)

scanned_doc.save("test_scanned.pdf")

doc.close()
scanned_doc.close()
