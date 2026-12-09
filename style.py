
import streamlit as st


def apply_styles():

    st.markdown("""
    <style>

    /* Main workspace */

    .stApp {
        background-color: #F9F8F4;
        color: #344A56;
    }

    .block-container {
        max-width: 1200px;
        padding-top: 2.8rem;
        padding-bottom: 3rem;
        padding-left: 3rem;
        padding-right: 3rem;
    }

    /* Editorial typography */

    h1, h2, h3 {
        font-family: Georgia, 'Times New Roman', serif;
        color: #344A56 !important;
        font-weight: 400 !important;
        letter-spacing: -0.6px;
    }

    p {
        line-height: 1.75;
    }

    /* Header */

    [data-testid="stHeader"] {
        background: #F9F8F4;
    }

    /* Sidebar */

    [data-testid="stSidebar"] {
        background-color: #EFEEE8;
        border-right: 1px solid #D9DCD9;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        font-family: Georgia, serif;
        font-weight: 400;
    }

    [data-testid="stSidebar"] hr {
        border-color: #D9DCD9;
    }

    /* Brand heading */

    .study-header {
        padding: 12px 0 24px 0;
        margin-bottom: 28px;
        border-bottom: 1px solid #D9DCD9;
    }

    .study-title {
        font-family: Georgia, serif;
        font-size: 46px;
        font-weight: 400;
        letter-spacing: -2px;
        color: #344A56;
        margin: 0;
    }

    .study-subtitle {
        font-family: Georgia, serif;
        font-size: 16px;
        font-style: italic;
        color: #74838A;
        margin-top: 7px;
    }

    .section-label {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: #74838A;
        margin-bottom: 12px;
    }

    /* Document uploader */

    [data-testid="stFileUploaderDropzone"] {
        background-color: #F9F8F4;
        border: 1px dashed #AAB8BC;
        border-radius: 4px;
        padding: 20px 12px;
    }

    /* Buttons */

    .stButton > button,
    .stDownloadButton > button {
        border: 1px solid #AAB8BC;
        border-radius: 4px;
        min-height: 42px;
        font-weight: 500;
        box-shadow: none;
        transition: background-color 0.15s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background-color: #E8EDEA;
        border-color: #526D7A;
        color: #344A56;
    }

    button[kind="primary"] {
        background-color: #526D7A !important;
        color: #FFFFFF !important;
        border: 1px solid #526D7A !important;
    }

    button[kind="primary"]:hover {
        background-color: #344A56 !important;
    }

    /* Document statistics */

    [data-testid="stMetric"] {
        background-color: #F9F8F4;
        border: 1px solid #D9DCD9;
        border-radius: 4px;
        padding: 16px 20px;
    }

    [data-testid="stMetricValue"] {
        font-family: Georgia, serif;
        color: #344A56;
        font-weight: 400;
    }

    [data-testid="stMetricLabel"] {
        color: #74838A;
    }

    /* Navigation tabs */

    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        border-bottom: 1px solid #D9DCD9;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 0;
        padding: 12px 4px;
        font-weight: 400;
    }

    .stTabs [aria-selected="true"] {
        color: #344A56;
        font-weight: 600;
    }

    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #526D7A;
        height: 2px;
    }

    /* Chat conversation */

    [data-testid="stChatMessage"] {
        background-color: transparent;
        border: none;
        border-bottom: 1px solid #E2E4DF;
        border-radius: 0;
        padding: 18px 8px;
        margin-bottom: 12px;
    }

    [data-testid="stChatInput"] {
        background-color: #F9F8F4;
        border-radius: 5px;
    }

    [data-testid="stChatInput"] textarea {
        line-height: 1.6;
    }

    /* Inputs */

    [data-baseweb="select"] > div {
        border-radius: 4px;
        border-color: #D9DCD9;
    }

    .stTextInput input,
    .stTextArea textarea {
        border-radius: 4px;
    }

    /* Expandable sections */

    [data-testid="stExpander"] {
        border: 1px solid #D9DCD9;
        border-radius: 4px;
        background-color: transparent;
    }

    /* Progress indicators */

    .stProgress [role="progressbar"] {
        border-radius: 2px;
    }

    /* Reading notes */

    .reading-note {
        background-color: #E8EDEA;
        border-left: 3px solid #526D7A;
        padding: 20px 24px;
        margin: 18px 0;
        font-family: Georgia, serif;
        font-size: 16px;
        line-height: 1.8;
        color: #48565C;
    }

    /* Empty workspace */

    .empty-study {
        max-width: 650px;
        margin: 70px auto;
        padding: 30px;
        text-align: center;
    }

    .empty-study h2 {
        font-family: Georgia, serif;
        font-size: 34px;
        font-weight: 400;
    }

    .empty-study p {
        color: #74838A;
        font-size: 15px;
        line-height: 1.8;
    }

    /* Footer */

    .study-footer {
        border-top: 1px solid #D9DCD9;
        padding-top: 16px;
        margin-top: 32px;
        color: #74838A;
        font-size: 12px;
    }

    @media (max-width: 768px) {

        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }

        .study-title {
            font-size: 36px;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 10px;
        }
    }
    /* Additional editorial refinements */

[data-testid="stMarkdownContainer"] p {
    font-size: 15px;
    line-height: 1.8;
}

[data-testid="stCaptionContainer"] p {
    font-size: 12px;
    color: #74838A;
}

[data-testid="stMetricValue"] {
    font-size: 30px;
    letter-spacing: -1px;
}

[data-testid="stMetric"] {
    border: none;
    border-top: 1px solid #D9DCD9;
    border-bottom: 1px solid #D9DCD9;
    border-radius: 0;
    padding: 18px 12px;
}

[data-testid="stChatMessage"] {
    padding: 20px 10px;
}

[data-testid="stSidebar"] .stButton {
    margin-top: 10px;
}

[data-testid="stSidebar"] .stMarkdown {
    margin-bottom: 4px;
}

[data-testid="stTextArea"] textarea {
    font-family: Georgia, serif;
    font-size: 16px;
    line-height: 1.9;
    background-color: #FDFCF9;
    color: #48565C;
}

[data-testid="stTextArea"] textarea:disabled {
    opacity: 1;
    -webkit-text-fill-color: #48565C;
}

[data-testid="stChatInput"] {
    border: 1px solid #D9DCD9;
}

hr {
    border-color: #D9DCD9 !important;
}

::selection {
    background: #DCE5E1;
    color: #344A56;
}

    </style>
    """, unsafe_allow_html=True)
