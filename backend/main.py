"""Anksh Rx demo API. Run: uvicorn main:app --reload"""
import io, re
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

app = FastAPI(title="Anksh Rx")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Tiny SYNTHETIC training set: shows the pipeline, proves nothing about accuracy.
DATA = {
 "Diastasis recti / postnatal": ["tummy bulge after delivery", "gap in abdominal muscles", "belly pooch after pregnancy", "delivery ke baad pet bahar", "doming in stomach postpartum"],
 "Back / spine": ["lower back pain while sitting", "kamar dard", "pain radiating down leg", "stiff back in morning", "slip disc history"],
 "Neck / shoulder": ["neck pain from laptop", "shoulder cannot lift arm", "gardan dard", "frozen shoulder stiffness", "upper trapezius tightness"],
 "Knee / joint": ["knee pain on stairs", "ghutne me dard", "swelling in knee", "ankle sprain", "joint pain while walking"],
}
X = [t for v in DATA.values() for t in v]
y = [k for k, v in DATA.items() for _ in v]
model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)), LogisticRegression(C=10)).fit(X, y)
RED = r"heavy bleeding|fever|chest pain|faint|severe pain|infected"

class Note(BaseModel):
    text: str

@app.post("/analyze")
def analyze(n: Note):
    t = n.text.lower()
    probs = model.predict_proba([t])[0]
    i = probs.argmax()
    gap = re.search(r"(\d(?:\.\d)?)\s*finger", t)
    pain = re.search(r"pain\s*(?:score\s*)?(\d{1,2})\s*/\s*10", t)
    return {
        "category": str(model.classes_[i]), "confidence": round(float(probs[i]), 2),
        "fingerGap": gap.group(1) if gap else "", "pain": pain.group(1) if pain else "",
        # keyword check does not understand "no fever": doctor must read the flag
        "redFlags": re.findall(RED, t),
    }

_ocr = None

@app.post("/ocr")
async def ocr(file: UploadFile = File(...)):
    """Deep learning: TrOCR reads ONE cropped line of handwritten English."""
    global _ocr
    try:
        from PIL import Image
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    except ImportError:
        raise HTTPException(501, "Install requirements-ocr.txt first")
    if _ocr is None:
        name = "microsoft/trocr-base-handwritten"
        _ocr = TrOCRProcessor.from_pretrained(name), VisionEncoderDecoderModel.from_pretrained(name)
    proc, net = _ocr
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    ids = net.generate(proc(img, return_tensors="pt").pixel_values, max_new_tokens=64)
    return {"text": proc.batch_decode(ids, skip_special_tokens=True)[0]}
