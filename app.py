
# ============================================================
# AMHARIC HEADLINE GENERATION PROTOTYPE
# ============================================================
import os
import streamlit as st
import torch

from pathlib import Path
from io import BytesIO
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from docx import Document
from pypdf import PdfReader


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Amharic Headline Generation System",
    page_icon="📰",
    layout="centered"
)


# ============================================================
# MODEL CONFIGURATION
# ============================================================




MODEL_ID = "PRPgAMIT/FinetunedmT5smallmodel"

@st.cache_resource
def load_model():
    token = os.environ.get("HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=token)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, token=token)
    return tokenizer, model
# ============================================================
# BUTTON STYLING
# ============================================================

st.markdown(
    """
    <style>
    div.stButton > button[kind="primary"] {
        background-color: #2E7D32;
        border-color: #2E7D32;
        color: white;
        font-weight: 600;
        min-height: 44px;
    }

    div.stButton > button[kind="primary"]:hover {
        background-color: #256628;
        border-color: #256628;
        color: white;
    }

    div.stButton > button:not([kind="primary"]) {
        min-height: 44px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD TRAINED MODEL AND TOKENIZER
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(
            f"Model folder not found: {MODEL_DIR}"
        )

    if not (MODEL_DIR / "config.json").is_file():
        raise FileNotFoundError(
            f"config.json was not found in {MODEL_DIR}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


try:
    with st.spinner("Loading the trained model..."):
        tokenizer, model = load_model()

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# ============================================================
# DOCUMENT TEXT EXTRACTION
# ============================================================

def extract_word_text(file_bytes):
    """Extract text from a Word .docx document."""

    document = Document(BytesIO(file_bytes))
    extracted_parts = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if text:
            extracted_parts.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [
                cell.text.strip()
                for cell in row.cells
                if cell.text.strip()
            ]

            if cells:
                extracted_parts.append(" | ".join(cells))

    return "\n".join(extracted_parts).strip()


def extract_pdf_text(file_bytes):
    """Extract selectable text from a PDF document."""

    reader = PdfReader(BytesIO(file_bytes))
    pages_text = []

    for page in reader.pages:
        page_text = page.extract_text() or ""

        if page_text.strip():
            pages_text.append(page_text.strip())

    return "\n\n".join(pages_text).strip()


# ============================================================
# CLEAR ARTICLE
# ============================================================

def clear_text():
    st.session_state["article_text"] = ""


# ============================================================
# GENERATE HEADLINE FUNCTION
# ============================================================

def generate_headline(text):
    """Generate a headline from the supplied article text."""

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=2048
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            num_beams=4,
            length_penalty=1.0,
            no_repeat_ngram_size=2,
            early_stopping=True
        )

    headline = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    ).strip()

    return headline


# ============================================================
# PAGE HEADER
# ============================================================

st.title("📰 Amharic Headline Generation system")

st.write(
    "Generate a concise Amharic headline from a news article "
    "using a trained mT5-based sequence-to-sequence model."
)


# ============================================================
# UPLOAD DOCUMENT OR PASTE NEWS
# ============================================================

st.subheader("Upload a document or paste the news")

uploaded_file = st.file_uploader(
    "Choose a Word or PDF file",
    type=["docx", "pdf"],
    help="Supported formats: .docx and .pdf"
)


# ============================================================
# EXTRACT DOCUMENT TEXT
# ============================================================

if uploaded_file is not None:

    st.caption(f"Selected file: {uploaded_file.name}")

    if st.button(
        "📄 Extract Text from Document",
        use_container_width=True
    ):

        try:
            file_bytes = uploaded_file.getvalue()

            if uploaded_file.name.lower().endswith(".docx"):
                extracted_text = extract_word_text(file_bytes)

            else:
                extracted_text = extract_pdf_text(file_bytes)

            if extracted_text:
                st.session_state["article_text"] = extracted_text

                st.success(
                    "Text extracted successfully. "
                    "Review or edit the article below."
                )

            else:
                st.warning(
                    "No selectable text was found. "
                    "Scanned PDFs require OCR."
                )

        except Exception as e:
            st.error(f"Document extraction failed: {e}")


# ============================================================
# ARTICLE TEXT BOX
# ============================================================

st.text_area(
    "የዜና ጽሑፍ",
    key="article_text",
    height=250,
    placeholder="አማርኛ ዜና/ጽሑፍ እዚህ አስገባ"
)


# ============================================================
# ACTION BUTTONS
# Located directly below the article text box
# ============================================================

generate_col, clear_col = st.columns([3, 1])

with generate_col:
    generate_clicked = st.button(
        "🚀 Generate Headline",
        type="primary",
        use_container_width=True
    )

with clear_col:
    st.button(
        "🗑️ Clear",
        on_click=clear_text,
        use_container_width=True
    )


# ============================================================
# GENERATE AND DISPLAY HEADLINE
# ============================================================

if generate_clicked:

    text = st.session_state["article_text"].strip()

    if not text:
        st.warning(
            "እባክዎ የአማርኛ ዜና ጽሑፍ ያስገቡ "
            "ወይም የWord/PDF ፋይል አውጥተው ጽሑፉን ያስገቡ።"
        )

    else:
        try:
            with st.spinner("Generating headline..."):
                headline = generate_headline(text)

            if headline:
                st.success("Headline generated successfully!")

                st.subheader("Generated Headline")
                st.write(headline)

            else:
                st.warning(
                    "The model returned an empty headline. "
                    "Please try another article."
                )

        except Exception as e:
            st.error(f"Headline generation failed: {e}")


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "mT5-based Amharic headline generation prototype | "
    "Running locally"
)
