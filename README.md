# EasyOCR Document Reader

A Streamlit OCR demo for printed English and Turkish document images using OpenCV preprocessing and EasyOCR.

## Setup on Windows

```powershell
cd C:\Users\affan\OneDrive\Desktop\ocr_easyocr_project
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The first EasyOCR run may take a few minutes because it downloads model files.

## Recommended settings

For phone photos of printed documents:

- OCR engine: EasyOCR
- Language: eng+tur
- Document correction: skip_warp first
- Preprocessing mode: original or sharpened

For flat/scanned documents:

- Document correction: auto or warp
- Preprocessing mode: auto_best

## Notes

This project is intended for printed document OCR. Handwriting, curved book pages, blur, shadows, and very small text may reduce accuracy.
