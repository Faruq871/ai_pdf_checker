# AI PDF Checker

A Streamlit application that extracts text from PDF documents and estimates AI-writing signals for Indonesian and English text.

## Features

- PDF upload and text extraction
- Indonesian and English text analysis
- Segment-level AI and human scores
- Document-level average score
- CSV report export
- Local model inference after downloading the model

## Technology

- Streamlit
- pypdf
- Hugging Face Transformers
- Optimum ONNX Runtime
- pandas

## Model

The application uses `saksara/ai-text-detector-onnx` from Hugging Face. Review the model card, training data, language coverage, label mapping, and license before relying on its output.

The detector's output is a model score, not a verified probability of AI authorship. It may misclassify human writing as AI-generated or AI-generated writing as human-written. Do not use the result as the sole basis for academic, employment, disciplinary, or other high-impact decisions.

## Requirements

Python 3.10 or newer is recommended.

## Run locally

```bash
git clone https://github.com/Faruq871/ai-pdf-checker.git
cd ai-content-checker
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The model is downloaded from Hugging Face on first use. The first analysis may take longer and requires an internet connection. Model files are cached for subsequent runs.

## PDF limitations

This version extracts selectable text using `pypdf`. It does not perform OCR, so scanned PDFs or image-only pages will not produce usable text. A future version can add OCR support.

## Project structure

```text
ai-pdf-checker/
├── .streamlit/
│   └── config.toml
├── app.py
├── detector.py
├── requirements.txt
├── README.md
└── .gitignore
```
