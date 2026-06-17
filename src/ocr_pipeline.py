from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple

try:
    import easyocr
except ImportError:
    easyocr = None


@dataclass
class OCRResult:
    text: str
    confidence: float
    mode_used: str
    corrected_used: str
    images: Dict[str, np.ndarray]


_EASYOCR_READERS: Dict[Tuple[str, ...], object] = {}


def resize_for_display(image: np.ndarray, max_width: int = 1200) -> np.ndarray:
    h, w = image.shape[:2]
    if w <= max_width:
        return image
    scale = max_width / float(w)
    return cv2.resize(image, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)


def limit_image_size(image: np.ndarray, max_side: int = 1800) -> np.ndarray:
    """Downscale huge phone images so OCR does not hang."""
    h, w = image.shape[:2]
    side = max(h, w)
    if side <= max_side:
        return image
    scale = max_side / float(side)
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(int(width_a), int(width_b))
    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(int(height_a), int(height_b))
    dst = np.array([[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def detect_document(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray | None]:
    original = image.copy()
    small = resize_for_display(image, 900)
    ratio = image.shape[1] / float(small.shape[1])

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(gray, 40, 140)
    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]

    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        area = cv2.contourArea(c)
        if len(approx) == 4 and area > 0.18 * small.shape[0] * small.shape[1]:
            pts = approx.reshape(4, 2).astype("float32") * ratio
            warped = four_point_transform(original, pts)
            return warped, pts.astype(int)

    return original, None


def preprocess_versions(image: np.ndarray) -> Dict[str, np.ndarray]:
    image = limit_image_size(image, 1800)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()

    versions: Dict[str, np.ndarray] = {}
    versions["original"] = image
    versions["gray"] = gray

    # Upscale helps small printed text.
    up = cv2.resize(gray, None, fx=1.7, fy=1.7, interpolation=cv2.INTER_CUBIC)
    versions["upscaled_gray"] = up

    # Contrast limited adaptive histogram equalization.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(up)
    versions["clahe_contrast"] = clahe

    # Sharpening.
    blur = cv2.GaussianBlur(up, (0, 0), 1.0)
    sharp = cv2.addWeighted(up, 1.7, blur, -0.7, 0)
    versions["sharpened"] = sharp

    # Threshold variants useful for scanned pages, sometimes bad for phone photos.
    otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    versions["otsu_threshold"] = otsu

    adaptive = cv2.adaptiveThreshold(clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11)
    versions["adaptive_threshold"] = adaptive

    return versions


def language_to_easyocr(lang: str) -> List[str]:
    if lang == "tur":
        return ["tr"]
    if lang == "eng+tur":
        return ["en", "tr"]
    return ["en"]


def get_easyocr_reader(lang: str):
    if easyocr is None:
        raise RuntimeError("EasyOCR is not installed. Run: pip install easyocr")
    langs = tuple(language_to_easyocr(lang))
    if langs not in _EASYOCR_READERS:
        # gpu=False is safer for most Windows laptops.
        _EASYOCR_READERS[langs] = easyocr.Reader(list(langs), gpu=False, verbose=False)
    return _EASYOCR_READERS[langs]


def easyocr_ocr(image: np.ndarray, lang: str = "eng+tur") -> Tuple[str, float]:
    reader = get_easyocr_reader(lang)
    if image.ndim == 2:
        img_for_ocr = image
    else:
        img_for_ocr = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    results = reader.readtext(
        img_for_ocr,
        detail=1,
        paragraph=False,
        contrast_ths=0.1,
        adjust_contrast=0.5,
        text_threshold=0.5,
        low_text=0.3,
        link_threshold=0.4,
        canvas_size=1800,
        mag_ratio=1.2,
    )

    # Sort top-to-bottom then left-to-right.
    def yx(item):
        box = np.array(item[0])
        return (box[:, 1].mean(), box[:, 0].mean())

    results = sorted(results, key=yx)
    lines = [r[1] for r in results if str(r[1]).strip()]
    confs = [float(r[2]) for r in results if str(r[1]).strip()]
    text = "\n".join(lines)
    confidence = (sum(confs) / len(confs) * 100.0) if confs else 0.0
    return text, confidence


def run_pipeline(
    bgr_image: np.ndarray,
    lang: str = "eng+tur",
    correction: str = "skip_warp",
    preprocess_mode: str = "original",
) -> OCRResult:
    source = limit_image_size(bgr_image, 2000)
    images: Dict[str, np.ndarray] = {"original": source}

    warped, corners = detect_document(source)
    if corners is not None:
        outline = source.copy()
        cv2.drawContours(outline, [corners.reshape(4, 1, 2)], -1, (0, 255, 0), 4)
        images["document_boundary"] = outline
    else:
        images["document_boundary"] = source.copy()

    candidates: List[Tuple[str, np.ndarray]] = []
    if correction == "warp":
        candidates = [("warp", warped)]
    elif correction == "auto":
        candidates = [("skip_warp", source), ("warp", warped)]
    else:
        candidates = [("skip_warp", source)]

    best_text = ""
    best_conf = -1.0
    best_mode = preprocess_mode
    best_corr = correction
    best_image = None

    modes_to_try = [preprocess_mode]
    if preprocess_mode == "auto_best":
        # Keep this small to avoid long hangs.
        modes_to_try = ["original", "sharpened", "clahe_contrast", "upscaled_gray"]

    for corr_name, cand in candidates:
        versions = preprocess_versions(cand)
        for mode in modes_to_try:
            img = versions.get(mode, versions["original"])
            try:
                text, conf = easyocr_ocr(img, lang=lang)
            except Exception as exc:
                text, conf = f"OCR error: {exc}", 0.0
            score = conf + min(len(text), 300) * 0.01
            if score > best_conf:
                best_text, best_conf = text, conf
                best_mode, best_corr = mode, corr_name
                best_image = img

    images["processed_for_ocr"] = best_image if best_image is not None else source
    return OCRResult(
        text=best_text,
        confidence=max(best_conf, 0.0),
        mode_used=best_mode,
        corrected_used=best_corr,
        images=images,
    )
