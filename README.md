# Multilingual Printed Document OCR System Using EasyOCR and OpenCV

## Overview

This project is a computer vision-based Optical Character Recognition (OCR) system for reading printed document images. The system focuses on recognizing English and Turkish printed text from uploaded images using a combination of image preprocessing techniques and EasyOCR.

The application provides a user-friendly Streamlit interface where users can upload document images, select image-type presets, apply preprocessing methods, and view the recognized text with confidence scores.

This project was developed as a Computer Vision course project and demonstrates how preprocessing and OCR engine selection affect text recognition performance on different document image conditions.

---

## Project Objectives

The main objectives of this project are:

* To build a working OCR-based document reader.
* To support printed English and Turkish text recognition.
* To improve OCR performance using computer vision preprocessing.
* To provide different presets for different image types.
* To evaluate OCR behavior on clean, low-contrast, scanned, and phone-captured document images.
* To identify limitations of OCR systems on difficult real-world inputs such as curved pages, blur, shadows, and handwriting.

---

## Features

* Upload document images through a Streamlit web interface.
* Recognize printed English text.
* Recognize printed Turkish text.
* Support mixed English and Turkish OCR.
* Use EasyOCR as the OCR recognition engine.
* Apply OpenCV-based preprocessing techniques.
* Provide preset settings for different input image types.
* Display OCR confidence score.
* Show original and processed image previews.
* Include test images and OCR output examples.

---

## Supported Image Types

The system works best with:

* Clean screenshots of text
* PDF page images
* Scanned printed documents
* Flat printed paper photographed from above
* Slightly tilted printed document photos
* Low-contrast printed documents

The system may perform poorly on:

* Handwritten text
* Curved book pages
* Blurry photos
* Strong shadows
* Very small text
* Complex layouts with tables, columns, or images
* Highly distorted perspective images

---

## Technologies Used

* Python
* Streamlit
* OpenCV
* EasyOCR
* NumPy
* Pillow

---

## Project Structure

```text
easyocr-document-reader/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   └── ocr_pipeline.py
│
├── Test_images/
│   └── sample input images used for testing
│
└── Test_outcomes/
    └── screenshots or outputs from OCR testing
```

---

## Methodology

The system follows a document OCR pipeline:

1. **Image Upload**
   The user uploads a document image using the Streamlit interface.

2. **Image Loading**
   The uploaded image is converted into a format suitable for OpenCV processing.

3. **Optional Document Correction**
   The system can attempt to detect document boundaries and apply perspective correction when the page border is clear.

4. **Preprocessing**
   Different preprocessing modes are available, including:

   * Original image
   * Sharpening
   * CLAHE contrast enhancement
   * Grayscale upscaling
   * Otsu thresholding
   * Adaptive thresholding
   * Automatic best-mode selection

5. **OCR Recognition**
   EasyOCR is used to detect and recognize printed text.

6. **Result Display**
   The extracted text, confidence score, selected preprocessing mode, and processed image preview are displayed to the user.

---

## Preset Modes

The application includes recommended presets to make the system easier to use.

| Preset                            | Recommended Use                                               |
| --------------------------------- | ------------------------------------------------------------- |
| Clean screenshot / PDF text       | Best for digital text images, screenshots, and PDF exports    |
| Flat phone photo of printed paper | Best for printed A4 pages photographed from above             |
| Slightly tilted document photo    | Attempts perspective correction when page borders are visible |
| Low contrast / gray paper         | Best for faded or weak-contrast printed text                  |
| Scanned black-white document      | Best for clean scanned documents                              |
| Difficult phone photo experiment  | Tries multiple preprocessing methods but may be slower        |

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/affanm506/easyocr-document-reader.git
cd easyocr-document-reader
```

### 2. Create a virtual environment

On Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

On macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

EasyOCR may download model files during the first run. This can take a few minutes depending on the internet connection.

---

## Running the Application

Start the Streamlit app with:

```bash
streamlit run app.py
```

If Streamlit is not recognized, use:

```bash
python -m streamlit run app.py
```

After running the command, open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

---

## How to Use

1. Open the Streamlit app.
2. Choose the preset that best matches the uploaded image.
3. Upload a printed document image.
4. Click **Run OCR**.
5. Review the recognized text and confidence score.
6. Try different presets if the result is not accurate.

---

## Testing

The repository includes sample test images and output examples:

```text
Test_images/
Test_outcomes/
```

The test images were used to evaluate the system under different conditions such as clean printed text, Turkish text, mixed-language text, and phone-captured documents.

The test outcomes show examples of OCR results and demonstrate both successful cases and limitations.

---

## Observations

The system performs well on clean printed documents, screenshots, scanned pages, and flat phone-captured document images. Results are generally better when the input image has strong contrast, clear printed characters, and minimal distortion.

The system performs worse when the image contains curved book pages, blur, shadows, very small text, or handwriting. These limitations are common in OCR systems and would require more advanced techniques such as page dewarping, blur correction, layout analysis, or handwriting-specific recognition models.

---

## Limitations

* The system is designed for printed text, not handwriting.
* OCR accuracy decreases for curved or folded pages.
* Blurry images reduce recognition quality.
* Very small text may not be recognized correctly.
* Complex layouts may cause incorrect reading order.
* Turkish character recognition depends on image clarity and font quality.

---

## Future Improvements

Possible future improvements include:

* Adding automatic blur detection.
* Adding automatic image quality scoring.
* Improving page boundary detection.
* Adding advanced page dewarping for curved book pages.
* Adding layout analysis for multi-column documents.
* Comparing EasyOCR with Tesseract, PaddleOCR, or TrOCR.
* Supporting more languages through EasyOCR.
* Exporting recognized text as `.txt` or `.pdf`.

---

## Conclusion

This project demonstrates a practical OCR document reader using computer vision preprocessing and EasyOCR. The system supports printed English and Turkish text recognition and provides multiple preprocessing presets for different document image types. While it performs best on clean and flat printed documents, the project also highlights real-world OCR challenges such as blur, shadows, curved pages, and low-quality phone images.

---

## Authors

- Affan Azim Maniyar - 2281418

- Immaduddin Allah Yar - 2284489

---

## Repository

```text
https://github.com/affanm506/easyocr-document-reader
```
