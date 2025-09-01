import os
import re
import cv2
import sys
import time
import math
import numpy as np
import pytesseract
from imutils.perspective import four_point_transform
from imutils import grab_contours
import sqlite3
from datetime import datetime
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import base64
from PIL import Image
import io
import json

# Initialize FastAPI app
app = FastAPI(title="ANPR System API", version="1.0.0")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080",      # Your frontend port
        "http://localhost:5173",      # Vite default port
        "http://localhost:3000",      # Create React App default port
        "http://127.0.0.1:8080",
        "http://127.0.0.1:5173",
        "http://26.53.56.32:8080",    # Your network IP
        "http://192.168.1.14:8080",   # Your network IP
        "http://192.168.1.15:8080"    # Your network IP
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database setup
DB_FILE = "plates.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS plates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            number TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            image_path TEXT NULL,
            confidence REAL NULL
        )
    """)
    
    # Check if we need to migrate old schema
    cursor.execute("PRAGMA table_info(plates)")
    columns = [column[1] for column in cursor.fetchall()]
    
    # Add image_path column if it doesn't exist
    if 'image_path' not in columns:
        cursor.execute("ALTER TABLE plates ADD COLUMN image_path TEXT NULL")
        print("[DB] Added image_path column")
    
    # Add confidence column if it doesn't exist
    if 'confidence' not in columns:
        cursor.execute("ALTER TABLE plates ADD COLUMN confidence REAL NULL")
        print("[DB] Added confidence column")
    
    conn.commit()
    conn.close()
    print("[DB] Database initialized and migrated")

def save_plate_to_db(number, image_path=None, confidence=None):
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO plates (number, timestamp, image_path, confidence) VALUES (?, ?, ?, ?)", 
                   (number, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), image_path, confidence))
    conn.commit()
    conn.close()
    print(f"[DB] Saved plate: {number}")

# Pydantic models for request/response
class PlateRecognitionResponse(BaseModel):
    success: bool
    plate_number: str
    timestamp: str
    confidence: Optional[float] = None
    processing_time: Optional[float] = None
    error: Optional[str] = None

class PlateHistoryItem(BaseModel):
    id: int
    number: str
    timestamp: str
    image_path: Optional[str] = None
    confidence: Optional[float] = None

class HealthCheckResponse(BaseModel):
    status: str
    message: str
    version: str

# =========================
# CONFIG
# =========================
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("uploads", exist_ok=True)

TESS_CONFIGS = [
    r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
    r'--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
]

PLATE_REGEX = re.compile(r'[A-Z0-9]{5,12}')

# =========================
# UTILS
# =========================
def save_dbg(name, img):
    path = os.path.join(OUTPUT_DIR, name)
    cv2.imwrite(path, img)

def ratio(a, b, eps=1e-6):
    return (a + eps) / (b + eps)

def clamp_angle(theta):
    return min(abs(theta), abs(90 - abs(theta)))

def order_box(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

# =========================
# PREPROCESS
# =========================
def enhance_contrast(gray):
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8,8))
    return clahe.apply(gray)

def preprocess(image):
    if image is None:
        raise ValueError("Invalid image input.")
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    gray = enhance_contrast(gray)
    gray = cv2.bilateralFilter(gray, d=11, sigmaColor=17, sigmaSpace=17)
    return gray

# =========================
# CANDIDATE DETECTION
# =========================
def plate_candidates(image):
    gray = preprocess(image)
    save_dbg("01_gray.png", gray)

    rect_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, rect_k)
    save_dbg("02_gradient.png", grad)

    grad = cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX)
    _, th = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    save_dbg("03_thresh.png", th)

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (25,3))
    closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k, iterations=2)
    save_dbg("04_closed.png", closed)

    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3,3)))
    save_dbg("05_open.png", closed)

    contours = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = grab_contours(contours)
    print(f"[DEBUG] Found {len(contours)} contours")

    (H, W) = image.shape[:2]
    candidates = []

    for c in contours:
        area = cv2.contourArea(c)
        if area < max(1000, 0.003 * W * H):
            continue

        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect)
        box = np.intp(box)

        w, h = rect[1]
        if w == 0 or h == 0:
            continue

        ar = max(ratio(w, h), ratio(h, w))
        if ar < 2.0 or ar > 7.5:
            continue

        angle = clamp_angle(rect[2])
        if angle > 20:
            continue

        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        poly_score = 1.0 if len(approx) in (4,5) else 0.6

        rect_area = w * h
        fill = ratio(area, rect_area)
        if fill < 0.45:
            continue

        ar_good = 1.0 - min(abs(ar - 4.0), 4.0)/4.0
        score = (0.4 * (area / (W*H))) + (0.35 * ar_good) + (0.25 * poly_score)
        candidates.append((score, box.astype("float32")))

    print(f"[DEBUG] Candidate boxes after filtering: {len(candidates)}")
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates

# =========================
# OCR
# =========================
def extract_plate(image, box):
    rect = order_box(box)
    warped = four_point_transform(image, rect)
    return warped

def binarize_variants(gray):
    outs = []
    _, t1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    outs.append(("otsu", t1))
    _, t2 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    outs.append(("otsu_inv", t2))
    t3 = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 31, 8)
    outs.append(("adaptive", t3))
    return outs

def ocr_plate(plate_bgr):
    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    gray = enhance_contrast(gray)
    gray = cv2.medianBlur(gray, 3)

    best_text = ""
    best_conf = -1
    variants = binarize_variants(gray)

    print("[DEBUG] Running OCR on candidate plate...")

    for tag, img in variants:
        save_dbg(f"plate_{tag}.png", img)
        for cfg in TESS_CONFIGS:
            data = pytesseract.image_to_data(img, config=cfg, output_type=pytesseract.Output.DICT)
            for i, txt in enumerate(data["text"]):
                txt = (txt or "").strip().upper().replace(" ", "")
                if not txt:
                    continue
                try:
                    conf = float(data["conf"][i])
                except:
                    conf = 0.0
                if conf > best_conf:
                    best_text = txt
                    best_conf = conf

    best_text = re.sub(r'[^A-Z0-9]', '', best_text)
    if best_text:
        print(f"[DEBUG] OCR result: {best_text} (confidence: {best_conf})")
    else:
        print("[DEBUG] OCR returned empty text")

    return best_text, best_conf

# =========================
# PIPELINES
# =========================
def recognize_from_image(img_path):
    image = cv2.imread(img_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    print(f"[INFO] Processing image: {img_path}")

    candidates = plate_candidates(image)
    if not candidates:
        print("[DEBUG] No plate candidates found")
        return "", 0.0

    final_text = ""
    final_confidence = 0.0
    for score, box in candidates[:6]:
        plate = extract_plate(image, box)
        txt, conf = ocr_plate(plate)
        if txt and conf > final_confidence:
            final_text = txt
            final_confidence = conf
            # Save the processed plate image
            plate_image_path = os.path.join(OUTPUT_DIR, f"detected_plate_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
            cv2.imwrite(plate_image_path, plate)
            save_plate_to_db(final_text, plate_image_path, final_confidence)
            print(f"[ANPR] Detected Plate: {final_text} with confidence: {final_confidence}")
            break

    if not final_text:
        print("[DEBUG] No valid plate text detected")

    return final_text, final_confidence

# =========================
# API ENDPOINTS
# =========================
@app.get("/")
async def root():
    return {"message": "ANPR System API", "version": "1.0.0"}

@app.get("/api/health", response_model=HealthCheckResponse)
async def health_check():
    return HealthCheckResponse(
        status="healthy",
        message="ANPR system is running",
        version="1.0.0"
    )

@app.post("/api/recognize/image", response_model=PlateRecognitionResponse)
async def recognize_image(file: UploadFile = File(...)):
    start_time = time.time()
    try:
        # Check if the file is an image
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Create uploads directory if it doesn't exist
        os.makedirs("uploads", exist_ok=True)
        
        # Save the uploaded file
        file_path = os.path.join("uploads", f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}")
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Process the image
        plate_text, confidence = recognize_from_image(file_path)
        processing_time = time.time() - start_time
        
        # Return the result
        return PlateRecognitionResponse(
            success=bool(plate_text),
            plate_number=plate_text,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            confidence=confidence,
            processing_time=processing_time
        )
        
    except Exception as e:
        return PlateRecognitionResponse(
            success=False,
            plate_number="",
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            error=str(e)
        )

@app.get("/api/history", response_model=List[PlateHistoryItem])
async def get_history(limit: int = 100):
    try:
        conn = sqlite3.connect(DB_FILE)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT id, number, timestamp, image_path, confidence FROM plates ORDER BY timestamp DESC LIMIT ?", (limit,))
        rows = cursor.fetchall()
        conn.close()
        
        history = []
        for row in rows:
            history.append(PlateHistoryItem(
                id=row['id'],
                number=row['number'],
                timestamp=row['timestamp'],
                image_path=row['image_path'],
                confidence=row['confidence']
            ))
        
        return history
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/stats")
async def get_stats():
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        
        # Get total count
        cursor.execute("SELECT COUNT(*) FROM plates")
        total = cursor.fetchone()[0]
        
        # Get today's count
        today = datetime.now().strftime("%Y-%m-%d")
        cursor.execute("SELECT COUNT(*) FROM plates WHERE date(timestamp) = ?", (today,))
        today_count = cursor.fetchone()[0]
        
        # Get most recent plate
        cursor.execute("SELECT number, timestamp FROM plates ORDER BY timestamp DESC LIMIT 1")
        recent = cursor.fetchone()
        
        conn.close()
        
        return {
            "total_records": total,
            "today_records": today_count,
            "most_recent": {
                "plate": recent[0] if recent else None,
                "timestamp": recent[1] if recent else None
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/debug/db")
async def debug_db():
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        
        # Check tables
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = cursor.fetchall()
        
        # Check plates table content
        cursor.execute("SELECT COUNT(*) as count FROM plates")
        count = cursor.fetchone()[0]
        
        # Check a few records
        cursor.execute("SELECT * FROM plates ORDER BY timestamp DESC LIMIT 5")
        sample_records = cursor.fetchall()
        
        conn.close()
        
        return {
            "tables": [table[0] for table in tables],
            "total_records": count,
            "sample_records": sample_records
        }
    
    except Exception as e:
        return {"error": str(e)}
# Serve static files (for detected plate images)
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

# Initialize database on startup
@app.on_event("startup")
async def startup_event():
    init_db()
    print("ANPR System API started")

# Main function to run the app
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)