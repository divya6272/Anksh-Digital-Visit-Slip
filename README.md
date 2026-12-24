# Anksh Digital Visit Slip (demo)

## Run
    cd backend && pip install -r requirements.txt && uvicorn main:app --reload
    python -m http.server 3000   # in a second terminal, from the project root     # open http://localhost:3000
Handwriting reading (large download): pip install -r requirements-ocr.txt
Without the backend the page still works using keyword rules.

## Interview story
1. Problem: handwritten slips are hard to read, get lost, and history is hard to find.
2. Solution: type once, get a clean slip, search old visits, warning words highlighted.
3. Tech: React (UI), FastAPI (Python), TF-IDF + logistic regression (ML), TrOCR (pretrained DL).
4. Demo: Fill sample patient > Analyse > Approve and save > Print > search the patient > New visit.

## Say this honestly
- The ML model is trained on 20 made-up examples. It shows the pipeline, not real accuracy.
- TrOCR is pretrained, reads one English line, and can misread. A person must check.
- The slip has no medicines. The doctor approves every slip.
- Real use needs login, an encrypted database, patient consent and real testing.

## Deploy on Vercel
Upload these files to a new GitHub repo, import it in Vercel, choose framework "Other", no build command, Deploy. Only index.html runs there; the Python backend is for your laptop.
