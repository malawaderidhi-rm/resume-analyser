import PyPDF2
import docx
import spacy
import re
import textstat

# We use a small spacy model. If not installed, handle it gracefully.
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Downloading English language model for spacy...")
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")

def extract_text_from_pdf(file_path_or_obj):
    text = ""
    try:
        reader = PyPDF2.PdfReader(file_path_or_obj)
        for page in reader.pages:
            text += page.extract_text() + "\n"
    except Exception as e:
        print(f"Error reading PDF: {e}")
    return text

def extract_text_from_docx(file_path_or_obj):
    text = ""
    try:
        doc = docx.Document(file_path_or_obj)
        for para in doc.paragraphs:
            text += para.text + "\n"
    except Exception as e:
        print(f"Error reading DOCX: {e}")
    return text

def clean_text(text):
    # Remove extra spaces, newlines
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def get_action_verbs(text):
    doc = nlp(text)
    action_verbs = []
    
    # Common action verbs lists can also be used instead of depending purely on SpaCy POS
    # Here we filter for verbs in past or present participle or base form
    for token in doc:
        if token.pos_ == "VERB" and not token.is_stop:
            action_verbs.append(token.lemma_.lower())
            
    return list(set(action_verbs))

def calculate_readability(text):
    if not text.strip():
        return 0
    return textstat.flesch_reading_ease(text)

def check_sections(text):
    text_lower = text.lower()
    
    # Common section headers
    education_keywords = ['education', 'academic background', 'qualification', 'degree']
    skills_keywords = ['skills', 'technologies', 'core competencies', 'technical skills']
    experience_keywords = ['experience', 'work history', 'employment', 'professional experience']
    
    has_education = int(any(word in text_lower for word in education_keywords))
    has_skills = int(any(word in text_lower for word in skills_keywords))
    has_experience = int(any(word in text_lower for word in experience_keywords))
    
    return has_education, has_skills, has_experience

def get_keyword_overlap(resume_text, job_description):
    # Very basic term frequency logic using sets or tfidf
    if not job_description.strip():
        return 0.0, [], []
        
    resume_doc = nlp(resume_text.lower())
    jd_doc = nlp(job_description.lower())
    
    resume_tokens = set([token.lemma_ for token in resume_doc if not token.is_stop and token.is_alpha])
    jd_tokens = set([token.lemma_ for token in jd_doc if not token.is_stop and token.is_alpha])
    
    if not jd_tokens:
        return 0.0, [], []
        
    overlap = resume_tokens.intersection(jd_tokens)
    missing = jd_tokens.difference(resume_tokens)
    
    match_score = len(overlap) / len(jd_tokens)
    
    return match_score, list(overlap), list(missing)

def extract_features(text, job_description=""):
    cleaned_text = clean_text(text)
    
    action_verbs = get_action_verbs(cleaned_text)
    readability = calculate_readability(cleaned_text)
    has_education, has_skills, has_experience = check_sections(cleaned_text)
    resume_length = len(cleaned_text.split())
    
    keyword_match_score, matched_keywords, missing_keywords = 0.0, [], []
    if job_description:
        keyword_match_score, matched_keywords, missing_keywords = get_keyword_overlap(cleaned_text, job_description)
    
    features = {
        'keyword_match_score': keyword_match_score,
        'num_action_verbs': len(action_verbs),
        'readability_score': readability,
        'has_education': has_education,
        'has_skills': has_skills,
        'has_experience': has_experience,
        'resume_length': resume_length
    }
    
    return features, matched_keywords, missing_keywords, action_verbs
