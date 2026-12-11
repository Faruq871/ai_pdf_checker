import io
import re
from datetime import datetime, timezone

import streamlit as st
import pandas as pd
from pypdf import PdfReader
from detector import AIDetector, DetectorError

st.set_page_config(
    page_title="AI Content Checker",
    layout="wide",
)

st.title("AI Content Checker")
st.caption("Inspect Indonesian and English PDF documents for AI-writing signals.")

st.warning(
    "This tool provides an automated estimate, not proof of AI authorship. "
    "AI detectors can produce false positives and false negatives, especially "
    "on edited, translated, short, or mixed human/AI text."
)


def extract_pdf_text(pdf_bytes: bytes) -> tuple[str, int]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("This PDF is password-protected.") from exc

    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text.strip():
            pages.append(f"[Page {page_number}]\n{text.strip()}")

    return "\n\n".join(pages), len(reader.pages)


def split_text(text: str, max_chars: int = 1200) -> list[str]:
    # Split on paragraph boundaries first, then split oversized paragraphs.
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n+", text)]
    paragraphs = [p for p in paragraphs if p]
    chunks, current = [], ""

    for paragraph in paragraphs:
        while len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(paragraph[:max_chars])
            paragraph = paragraph[max_chars:]

        candidate = f"{current} {paragraph}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = paragraph

    if current:
        chunks.append(current)

    return chunks


with st.sidebar:
    st.header("Settings")
    st.write("**Languages:** Indonesian and English")
    st.write("**Analysis:** Per text segment")
    st.caption("The detector runs locally after the model is downloaded.")

uploaded_file = st.file_uploader(
    "Upload a PDF document",
    type=["pdf"],
    help="Text-based PDFs are supported. Scanned PDFs need OCR and are not processed in this version.",
)

if uploaded_file:
    st.info(f"Selected file: **{uploaded_file.name}** · {uploaded_file.size / 1024:.1f} KB")

    if st.button("Analyze PDF", type="primary", use_container_width=True):
        try:
            with st.spinner("Extracting PDF text..."):
                extracted_text, page_count = extract_pdf_text(uploaded_file.getvalue())

            if not extracted_text.strip():
                st.error(
                    "No selectable text was found. This may be a scanned PDF. "
                    "OCR support is not included in this version."
                )
                st.stop()

            chunks = split_text(extracted_text)
            if len(extracted_text.strip()) < 300:
                st.error("The document contains too little text for a meaningful analysis (minimum 300 characters).")
                st.stop()

            st.write(f"Extracted **{len(extracted_text):,} characters** from **{page_count} pages**.")
            st.write(f"Analysis will use **{len(chunks)} segments**.")

            detector = AIDetector()
            results = []

            progress = st.progress(0)
            status = st.empty()

            for index, chunk in enumerate(chunks, start=1):
                status.write(f"Analyzing segment {index} of {len(chunks)}...")
                prediction = detector.predict(chunk)
                results.append({
                    "Segment": index,
                    "AI score (%)": round(prediction["ai_score"] * 100, 1),
                    "Human score (%)": round(prediction["human_score"] * 100, 1),
                    "Text": chunk,
                })
                progress.progress(index / len(chunks))

            status.success("Analysis completed.")

            df = pd.DataFrame(results)
            average_ai = float(df["AI score (%)"].mean())
            average_human = float(df["Human score (%)"].mean())

            st.divider()
            st.subheader("Overall estimate")
            metric1, metric2, metric3 = st.columns(3)
            metric1.metric("Average AI signal", f"{average_ai:.1f}%")
            metric2.metric("Average human signal", f"{average_human:.1f}%")
            metric3.metric("Analyzed segments", len(results))

            st.caption(
                "The document score is the unweighted mean of segment scores. "
                "It is not a calibrated probability that the document was written by AI."
            )

            st.subheader("Segment results")
            st.dataframe(
                df[["Segment", "AI score (%)", "Human score (%)"]],
                use_container_width=True,
                hide_index=True,
            )

            for item in results:
                with st.expander(
                    f"Segment {item['Segment']} — AI signal {item['AI score (%)']:.1f}%"
                ):
                    st.write(item["Text"])

            report = df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Download segment report (CSV)",
                data=report,
                file_name=f"{uploaded_file.name.rsplit('.', 1)[0]}_ai_check.csv",
                mime="text/csv",
                use_container_width=True,
            )

        except (ValueError, DetectorError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.caption("Check the model download, package versions, and application logs.")

st.divider()
st.caption("AI Content Checker · Streamlit · Local inference")
