# The Study

### AI-Powered Document Assistant

The Study is a local AI reading workspace for exploring PDFs, generating reading notes, and asking document-grounded questions. It combines retrieval-augmented generation (RAG), hybrid search, OCR, and conversational memory with a Streamlit interface.

## Features

- PDF text extraction and OCR for scanned pages
- Quick and complete summarization with multiple output formats
- Hybrid semantic and BM25 keyword retrieval
- Document structure-aware retrieval and multi-query evidence selection
- Adaptive generation token budgets and streamed responses
- Evidence ID mapping to PDF page references
- Session-based conversational memory
- Local embedding and summary caching
- Optional GPU acceleration through Ollama

## Architecture

```mermaid
flowchart TD
    A[PDF upload] --> B[Text extraction and OCR]
    B --> C[Document structure and chunking]
    C --> D[Embedding and BM25 indexes]
    B --> S[Quick or complete summarization]
    Q[User question] --> M[Conversational context]
    M --> R[Hybrid retrieval and evidence selection]
    D --> R
    R --> G[Qwen generation via Ollama]
    G --> V[Citation mapping and validation]
    V --> U[Streamlit response]
    S --> U
```

## Technology stack

| Component | Technology |
|---|---|
| Interface | Streamlit |
| Language model | Qwen2.5:3B via Ollama |
| Embeddings | nomic-embed-text |
| Retrieval | NumPy, cosine similarity, BM25 |
| PDF processing | PyMuPDF, Tesseract OCR |
| Tokenization | Hugging Face Transformers |
| API communication | Requests |
| Acceleration | Optional Vulkan GPU backend |

## Installation

Install Python, Ollama and Tesseract OCR. Development was performed on Windows. Check the Tesseract language-data path in `pdf_processor.py` and adjust it for your installation if necessary.

Clone or download this repository and open its root directory. In Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Ensure Ollama is running. If it is not, start it in a separate terminal:

```powershell
ollama serve
```

Run the application:

```powershell
streamlit run app.py
```

The tokenizer may require an initial Hugging Face download. PyTorch is not required for Ollama inference. A clean installation on other systems has not yet been verified.

### Optional GPU acceleration

On compatible Windows systems, stop the existing Ollama server before starting a new one with these environment variables:

```powershell
$env:OLLAMA_VULKAN="1"
$env:OLLAMA_IGPU_ENABLE="1"
ollama serve
```

GPU support depends on hardware, drivers and the installed Ollama version. Use `ollama ps` after loading a model to inspect processor allocation.

## Usage

1. Upload a PDF and select **Open document**.
2. Use **Reading Notes** to generate a quick or complete summary.
3. Use **Discussion** to ask questions and follow-ups.
4. Use **Original text** to inspect extracted pages.
5. Clear the conversation to reset conversational context.

## Project structure

```text
.streamlit/               Streamlit configuration
tests/                   Development tests and benchmarks
app.py                    Application interface
style.py                  Interface styling
pdf_processor.py          PDF extraction and chunking
document_structure.py     Section and chapter detection
llm.py                    Ollama integration
summarizer.py             Summary generation
rag.py                    Retrieval and answer generation
query_processor.py        Query decomposition
evidence_selector.py      Evidence selection
citation_validator.py     Evidence reference mapping
generation_controller.py  Output budget and completion handling
memory.py                 Conversational context
requirements.txt          Python dependencies
```

## Evaluation and performance

Development benchmarks on a laptop with Intel Iris Xe graphics and 16 GB RAM included:

| Test | Earlier run | Optimized run | Time reduction |
|---|---:|---:|---:|
| Quick summary, 40-page PDF | 75.73 s | 32.80 s | 56.7% |
| Complete summary, same PDF | 305.69 s | 269.17 s | 11.9% |

These are individual development measurements, not controlled hardware-independent benchmarks. Caching, model warm-up, prompt length and output length affect timing.

In a five-question final conversational test, four answers were reported correct (80%). This small test is not a general accuracy estimate. An earlier five-generation test produced valid evidence IDs in all five completed responses, but citation validity does not establish factual support.

## Known limitations

- Retrieval may miss relevant passages, particularly in broad or multi-part questions.
- The small local model can produce incorrect or incomplete answers even when relevant evidence is retrieved.
- Pronoun resolution and topic changes can be unreliable in follow-up questions.
- Citation validation checks reference mapping, not whether every claim is entailed by the source.
- Quick summaries use representative passages and may omit details.
- OCR quality depends on scan quality and installed language data.
- Chapter detection may miss headings with spelled-out numbers.
- Development tests moved into `tests/` may need import-path or fixture adjustments. Private PDF fixtures are not included.

## Future improvements

- Stronger follow-up query resolution
- Claim-level citation verification
- Broader retrieval and answer-quality evaluation
- Improved chapter detection and OCR robustness
- Cross-platform installation testing

## Author

Bristi Saha — BSc Data Science student

Built as a practical project in local LLM inference, document processing, retrieval-augmented generation and AI application engineering.
