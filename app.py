
import copy
import hashlib
import time
from pathlib import Path
from textwrap import dedent

import streamlit as st

from style import apply_styles
from pdf_processor import extract_pdf, create_chunks
from rag import BookRAG
from summarizer import summarize_book


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="The Study",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_styles()


def render_html(content):
    st.html(dedent(content).strip())


# ==================================================
# SESSION STATE
# ==================================================

defaults = {
    "pages": [],
    "chunks": [],
    "rag": None,
    "messages": [],
    "summaries": {},
    "processed": False,
    "file_id": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = copy.deepcopy(value)


# ==================================================
# APPLICATION HEADER
# ==================================================

render_html("""
<div class="study-header">
    <div class="study-title">The Study.</div>
    <div class="study-subtitle">
        A space for curious minds.
    </div>
</div>
""")


# ==================================================
# LIBRARY SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("## Your library")

    st.caption(
        "A personal workspace for reading, "
        "learning and discovery."
    )

    st.divider()

    render_html("""
    <div class="section-label">
        01 / Documents
    </div>
    """)

    uploaded_file = st.file_uploader(
        "Add a document",
        type=["pdf"],
        help="Upload a book, research paper or PDF document."
    )

    if uploaded_file:

        st.caption("CURRENT DOCUMENT")

        st.markdown(
            f"**{uploaded_file.name}**"
        )

        file_size = uploaded_file.size / (1024 * 1024)

        st.caption(
            f"PDF document · {file_size:.2f} MB"
        )

    st.divider()

    model = "qwen2.5:3b"

    # Preserve original file identification logic

    file_id = (
        hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()
        if uploaded_file else None
    )

    if file_id != st.session_state.file_id:

        for key, value in defaults.items():
            st.session_state[key] = copy.deepcopy(value)

        st.session_state.file_id = file_id

    process_button = st.button(
        "Open document",
        use_container_width=True,
        type="primary",
        disabled=uploaded_file is None
    )

    st.divider()

    render_html("""
    <div class="section-label">
        02 / Workspace
    </div>
    """)

    if st.button(
        "Clear conversation",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()

    if st.session_state.processed:
        st.caption("● Document ready")
    else:
        st.caption("○ Awaiting document")

    render_html("""
    <div class="study-footer">
        <strong>The Study.</strong>
        <br><br>
        A quieter way to learn.
        <br><br>
        Local language model<br>
        Document-grounded retrieval<br>
        Automatic text recognition
        <br><br>
        Powered by Qwen &amp; Ollama.
    </div>
    """)


# ==================================================
# DOCUMENT PROCESSING
# Original backend logic retained
# ==================================================

if process_button and uploaded_file:

    st.session_state.processed = False
    st.session_state.summaries = {}
    st.session_state.messages = []
    st.session_state.rag = None

    st.markdown("### Preparing your document")

    st.caption(
        "Reading the pages and organizing "
        "the document for exploration."
    )

    ocr_progress = st.progress(0)
    ocr_status = st.empty()

    index_progress = st.progress(0)
    index_status = st.empty()

    def extraction_progress(current, total, method):

        ocr_progress.progress(
            current / max(total, 1)
        )

        ocr_status.caption(
            f"Reading page {current} of {total} · {method}"
        )

    def embedding_progress(current, total):

        index_progress.progress(
            current / max(total, 1)
        )

        index_status.caption(
            f"Organizing passages: {current} of {total}"
        )

    try:

        pages = extract_pdf(
            uploaded_file.getvalue(),
            progress=extraction_progress
        )

        if not any(p["text"].strip() for p in pages):
            raise ValueError(
                "No readable text found in the PDF. "
                "Scanned PDFs require OCR."
            )

        chunks = create_chunks(pages)

        st.session_state.pages = pages
        st.session_state.chunks = chunks

        rag = BookRAG()

        rag.build_index(
            chunks,
            progress=embedding_progress
        )

        st.session_state.rag = rag
        st.session_state.processed = True

        st.success(
            "Your document is ready to explore."
        )

    except Exception as e:
        st.error(f"Processing failed: {e}")

    finally:
        ocr_progress.empty()
        ocr_status.empty()
        index_progress.empty()
        index_status.empty()


# ==================================================
# ACTIVE DOCUMENT WORKSPACE
# ==================================================

if st.session_state.processed:

    pages = st.session_state.pages
    chunks = st.session_state.chunks

    # Derive document title from uploaded filename

    document_title = (
        Path(uploaded_file.name).stem
        .replace("_", " ")
        .replace("-", " ")
        if uploaded_file
        else "Untitled document"
    )

    st.caption("LIBRARY / CURRENT DOCUMENT")

    st.header(document_title)

    st.caption("Ready for exploration")

    st.divider()

    summary_tab, chat_tab, preview_tab = st.tabs(
        ["Reading Notes", "Discussion", "Original text"]
    )


    # ==============================================
    # READING NOTES
    # ==============================================

    with summary_tab:
        st.markdown("### Notes from your reading")
        st.caption("Discover the main ideas or explore the document in depth.")

        left, right = st.columns(2)
        with left:
            summary_mode = st.radio(
                "Summary mode", ["Quick", "Complete"],
                horizontal=True, key="reading_mode"
            )
        with right:
            summary_type = st.selectbox(
                "Summary format",
                ["Short", "Detailed", "Bullet-point", "Study Notes"],
                key="reading_format"
            )

        if summary_mode == "Quick":
            st.caption("Quick mode uses selected passages. It may miss details and is not full-document coverage.")
        else:
            st.caption("Complete mode processes all readable text in sections. Large documents may take several minutes or longer.")

        summary_key = (summary_mode, summary_type, model)
        generate = st.button("Generate summary", type="primary", key="generate_reading_notes")
        output = st.empty()

        if generate:
            progress_bar = st.progress(0)
            status = st.empty()
            status.caption("Preparing reading notes...")
            summary_parts = []
            summary_last_render = [0.0]

            def summary_progress(current, total):
                fraction = min(1.0, max(0.0, current / max(total, 1)))
                progress_bar.progress(fraction)
                if fraction >= 0.95:
                    status.caption("Writing final summary...")
                else:
                    status.caption(f"Processing document · {fraction:.0%}")

            def summary_on_token(token):
                summary_parts.append(token)
                now = time.monotonic()
                if now - summary_last_render[0] >= 0.08:
                    output.markdown("".join(summary_parts) + " ▌")
                    summary_last_render[0] = now

            try:
                result = summarize_book(
                    pages, summary_type=summary_type, model=model,
                    progress=summary_progress, mode=summary_mode,
                    on_token=summary_on_token
                )
                st.session_state.summaries[summary_key] = result
                st.success("Your reading notes are ready.")
            except Exception as e:
                output.empty()
                st.error(f"Summary failed: {e}")
            finally:
                progress_bar.empty()
                status.empty()

        saved_summary = st.session_state.summaries.get(summary_key)
        if saved_summary:
            output.markdown(saved_summary)
            st.download_button(
                "Download reading notes", data=saved_summary,
                file_name=f"reading_notes_{summary_mode.lower()}_{summary_type.lower().replace(' ', '_')}.md",
                mime="text/markdown", key="download_reading_notes"
            )


    # ==============================================
    # DOCUMENT DISCUSSION
    # ==============================================

    with chat_tab:

        st.markdown("### In conversation with the text")

        st.caption(
            "Explore ideas, clarify concepts and ask "
            "questions grounded in your document. "
            "Whole-document overviews use selected passages, not every page."
        )

        if not st.session_state.messages:

            render_html("""
            <div class="reading-note">
                Curiosity is the beginning of understanding.
                <br><br>
                What would you like to discover
                within these pages?
            </div>
            """)

            st.caption("A FEW PLACES TO BEGIN")

            st.markdown("""
            - Give me an overview of this document.
            - Explain an important concept in simple terms.
            - What conclusions does the author draw?
            - Create study notes from this document.
            """)

        # Existing conversation history

        for message in st.session_state.messages:

            avatar = (
                "👤"
                if message["role"] == "user"
                else "📖"
            )

            with st.chat_message(
                message["role"],
                avatar=avatar
            ):

                st.caption(
                    "You"
                    if message["role"] == "user"
                    else "The Study"
                )

                st.markdown(message["content"])

                if message.get("sources"):

                    st.caption(
                        "Retrieved PDF pages: " +
                        ", ".join(
                            map(str, message["sources"])
                        )
                    )

        question = st.chat_input(
            "What would you like to understand?"
        )

        if question:

            prior_history = list(st.session_state.messages)
            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message(
                "user",
                avatar="👤"
            ):

                st.caption("You")
                st.markdown(question)

            with st.chat_message(
                "assistant",
                avatar="📖"
            ):

                st.caption("The Study")

                status = st.empty()
                status.caption("Looking through the pages...")
                response_box = st.empty()
                parts = []
                last_render = [0.0]

                def on_token(token):
                    parts.append(token)
                    if len(parts) == 1:
                        status.empty()
                    now = time.monotonic()
                    if now - last_render[0] >= 0.08:
                        response_box.markdown("".join(parts) + " ▌")
                        last_render[0] = now

                try:
                    answer, sources = st.session_state.rag.answer(
                        question,
                        model=model,
                        on_token=on_token,
                        history=prior_history
                    )
                    status.empty()
                    response_box.markdown(answer)

                    if sources:
                        st.caption(
                            "Retrieved PDF pages: " +
                            ", ".join(map(str, sources))
                        )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as e:
                    status.empty()
                    response_box.empty()
                    st.error(f"Chat failed: {e}")


    # ==============================================
    # ORIGINAL DOCUMENT
    # ==============================================

    with preview_tab:

        st.markdown("### Between the pages")

        st.caption(
            "Explore the extracted text from "
            "individual pages of your document."
        )

        page_numbers = [
            page["page"] for page in pages
        ]

        selected_page = st.selectbox(
            "Navigate to page",
            page_numbers,
            format_func=lambda x: f"Page {x}"
        )

        selected_text = next(
            page["text"]
            for page in pages
            if page["page"] == selected_page
        )

        selected_method = next(
            page.get("method", "Unknown")
            for page in pages
            if page["page"] == selected_page
        )

        st.divider()

        left, right = st.columns([3, 1])

        with left:
            st.markdown(f"### Page {selected_page}")

        with right:
            st.caption(
                f"Extraction: {selected_method}"
            )

        st.text_area(
            "Original extracted text",
            selected_text,
            height=450,
            disabled=True,
            label_visibility="collapsed"
        )

        st.caption(
            f"{len(selected_text.split()):,} words "
            "on this page"
        )


# ==================================================
# EMPTY WORKSPACE
# ==================================================

else:

    render_html("""
    <div class="empty-study">

        <svg width="110" height="85"
             viewBox="0 0 110 85"
             fill="none"
             xmlns="http://www.w3.org/2000/svg">

            <path d="M55 22
                     C38 9 18 11 7 15
                     L7 65
                     C24 59 40 62 55 74
                     C70 62 86 59 103 65
                     L103 15
                     C92 11 72 9 55 22Z"
                  stroke="#526D7A"
                  stroke-width="1.5"/>

            <path d="M55 22V74"
                  stroke="#526D7A"
                  stroke-width="1.5"/>

            <path d="M17 27C29 25 39 28 46 33
                     M17 38C29 36 39 39 46 44
                     M17 49C29 47 39 50 46 55
                     M64 33C73 28 83 25 93 27
                     M64 44C73 39 83 36 93 38
                     M64 55C73 50 83 47 93 49"
                  stroke="#AAB8BC"
                  stroke-width="1.2"/>

        </svg>

        <div class="section-label"
             style="margin-top:24px;">
            Your personal reading workspace
        </div>

        <h2>Every page holds a discovery.</h2>

        <p>
            Bring a book, research paper or document
            into your workspace. Explore its ideas,
            request summaries and ask questions
            at your own pace.
        </p>

        <p style="font-style:italic;">
            Begin by adding a PDF to your library.
        </p>

    </div>
    """)

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:

        render_html("""
        <div class="section-label">01 / Read</div>
        """)

        st.markdown("### Explore the text")

        st.write(
            "Read extracted content from books, "
            "academic papers and scanned documents."
        )

    with col2:

        render_html("""
        <div class="section-label">02 / Reflect</div>
        """)

        st.markdown("### Request a summary")

        st.write(
            "Explore the main ideas through "
            "AI-generated summaries and study notes."
        )

    with col3:

        render_html("""
        <div class="section-label">03 / Discover</div>
        """)

        st.markdown("### Ask meaningful questions")

        st.write(
            "Understand complex ideas through "
            "document-grounded AI conversations."
        )


# ==================================================
# APPLICATION FOOTER
# ==================================================

render_html("""
<div class="study-footer">
    The Study. &nbsp; / &nbsp;
    Read thoughtfully. Learn deeply.

    <span style="float:right;">
        A local AI reading companion
    </span>
</div>
""")