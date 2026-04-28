import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
from src.nlp_utils import extract_text_from_pdf, extract_text_from_docx, extract_features

app = FastAPI(title="ATS Analyzer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

regressor = joblib.load('models/ats_scorer.pkl')
classifier = joblib.load('models/ats_classifier.pkl')

@app.post("/analyze")
async def analyze_resume(file: UploadFile = File(...), job_description: str = Form("")):
    try:
        if file.filename.endswith('.pdf'):
            resume_text = extract_text_from_pdf(file.file)
        elif file.filename.endswith('.docx'):
            resume_text = extract_text_from_docx(file.file)
        else:
            return {"error": "Unsupported file format. Please upload PDF or DOCX."}
            
        if not resume_text.strip():
            return {"error": "Could not extract text from the file."}
            
        features, matched_kw, missing_kw, verbs = extract_features(resume_text, job_description)
        feature_vector = pd.DataFrame([features])
        
        score = float(regressor.predict(feature_vector)[0])
        classification = classifier.predict(feature_vector)[0]
        
        return {
            "success": True,
            "score": round(score, 1),
            "classification": classification,
            "features": features,
            "matched_kw": matched_kw,
            "missing_kw": missing_kw,
            "verbs": verbs
        }
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
