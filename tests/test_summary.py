import time

from pathlib import Path
from pdf_processor import extract_pdf
from summarizer import summarize_book

pdf_path = input("Enter PDF path: ").strip().strip('"')

pages = extract_pdf(
    Path(pdf_path).read_bytes()
)

start = time.perf_counter()

summary = summarize_book(
    pages,
    summary_type="Short",
    model="qwen2.5:3b",
    mode="Complete",
    use_cache=False,
    on_token=lambda token: print(
        token, end="", flush=True
    )
)

print("\n")
print("=" * 50)
print("BENCHMARK COMPLETED")
print(f"Total time: {time.perf_counter() - start:.2f} seconds")
print("=" * 50)