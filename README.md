# ATS Resume Analyzer 🚀

A complete machine learning project that analyzes resumes, predicts how ATS-friendly they are, and provides actionable improvement suggestions. Built with Python, Streamlit, scikit-learn, and NLP libraries.

## ✨ Features
*   **Resume Upload:** Accepts `PDF` or `DOCX` files and extracts text automatically.
*   **ATS Score Predictor:** Uses a Random Forest Regressor trained to predict a resume score based on formatting, content length, readability, keyword matching, and section presence.
*   **NLP Driven Keyword Analysis:** Compares your resume against a provided job description to highlight matched and missing keywords using `spaCy`.
*   **Resume Improvements:** Provides suggestions such as adding missing sections (Experience, Education, Skills), increasing action verbs, or optimizing length.
*   **Classification System:** Categorizes the resume as **Strong**, **Average**, or **Weak**.
*   **Premium UI:** A high-quality, aesthetic, responsive Streamlit dashboard with real-time visual charts using `Plotly`.

## 📂 Project Structure

```
ats-resume-analyzer/
├── app.py                   # Main Streamlit Application frontend
├── requirements.txt         # Python dependencies
├── src/
│   ├── generate_data.py     # Script to generate synthetic resume dataset
│   ├── train_model.py       # Script to train RF Regressor and Classifier
│   └── nlp_utils.py         # Utility functions for text extraction, spacy NER, keyword matching
├── models/                  # Directory containing serialized models
│   ├── ats_scorer.pkl
│   ├── ats_classifier.pkl
│   └── features.pkl
└── data/                    # Dataset directory
    └── resume_data.csv      # Generated dataset
```

## 🛠️ Setup Instructions

1.  **Clone this repository** (or copy all contents to your local directory).
2.  **Navigate directly** into the project folder:
    ```bash
    cd ats-resume-analyzer
    ```
3.  **Create a Virtual Environment & Install Dependencies:**
    ```bash
    python -m venv venv
    
    # On Windows:
    .\venv\Scripts\activate
    
    # On macOS/Linux:
    source venv/bin/activate
    
    pip install -r requirements.txt
    python -m spacy download en_core_web_sm
    ```
4.  **Generate Data and Train Models:** (If `models/` directory is not already populated)
    ```bash
    cd src
    python generate_data.py
    python train_model.py
    cd ..
    ```
5.  **Run the App:**
    ```bash
    streamlit run app.py
    ```

## 🧠 Approach

1.  **Synthetic Data Generation:** 
    Since high-quality resume data mapped to true ATS scores can be difficult to source, we created a rule-based engine `generate_data.py` that generates thousands of varied resume profiles.
2.  **Machine Learning:**
    Using tabular data extracted by our rule engine, we train `scikit-learn`'s `RandomForestRegressor` and `RandomForestClassifier` simultaneously to predict an absolute ATS score (0-100) and a discrete category mapping.
3.  **NLP Analytics:**
    For the live application, Python's `spaCy` library tokenizes and parses the text into Action Verbs, checks for presence of core sections, computes `Flesch Reading Ease` scores, and runs term-intersection for job description keywords.

## 🤝 Contributing
Contributions, issues, and feature requests are welcome!

## 📝 License
This project is open-source and available under the MIT License.
