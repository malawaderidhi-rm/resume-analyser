import streamlit as st
import pandas as pd
import joblib
import os
import plotly.graph_objects as go
from src.nlp_utils import extract_text_from_pdf, extract_text_from_docx, extract_features

st.set_page_config(page_title="ATS Resume Analyzer", page_icon="✨", layout="wide")

# Advanced Premium Clean CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Background & Global */
    .stApp {
        background-color: #fafafa;
    }
    
    .main .block-container {
        padding-top: 2rem;
        max-width: 1200px;
    }
    
    /* Headers */
    .app-title {
        text-align: center;
        font-weight: 800;
        font-size: 3.5rem;
        color: #111827;
        margin-bottom: 0.5rem;
        letter-spacing: -0.03em;
        background: linear-gradient(135deg, #1d4ed8, #4f46e5);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .app-subtitle {
        text-align: center;
        font-weight: 500;
        font-size: 1.2rem;
        color: #6b7280;
        margin-bottom: 3rem;
    }
    
    /* Upload Box & Inputs Area */
    div[data-testid="stFileUploader"] {
        padding: 1.5rem;
        border-radius: 16px;
        background: #ffffff;
        border: 1px solid #e5e7eb;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.03);
    }
    
    div[data-testid="stTextArea"] textarea {
        border-radius: 16px;
        border: 1px solid #e5e7eb;
    }

    /* Score Card */
    .score-card {
        background: #ffffff;
        padding: 2rem;
        border-radius: 20px;
        border: 1px solid #f3f4f6;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.05);
        text-align: center;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        height: 100%;
        transition: transform 0.2s ease;
    }
    .score-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 30px -5px rgba(0, 0, 0, 0.1);
    }
    
    .metric-value {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #1d4ed8, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.2;
    }
    
    .metric-label {
        color: #4b5563;
        font-size: 1rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }
    
    /* Detailed Metrics */
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        color: #1f2937;
    }
    
    /* Tags */
    .tags-container {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
        margin-top: 1rem;
    }
    .tag {
        display: inline-flex;
        align-items: center;
        padding: 0.4rem 1rem;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        transition: all 0.2s;
    }
    
    .tag-missing {
        background-color: #fef2f2;
        color: #dc2626;
        border: 1px solid #fecaca;
    }
    .tag-matched {
        background-color: #f0fdf4;
        color: #16a34a;
        border: 1px solid #bbf7d0;
    }
    
    /* Button */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        color: white;
        font-weight: 600;
        font-size: 1.1rem;
        padding: 0.75rem 0;
        border-radius: 12px;
        border: none;
        transition: all 0.2s ease;
        margin-top: 1.5rem;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #4338ca, #6d28d9);
        color: white;
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(79, 70, 229, 0.3);
    }
    
    /* Sections Headers */
    .section-header {
        font-size: 1.6rem;
        font-weight: 700;
        color: #111827;
        margin-bottom: 1.2rem;
        margin-top: 2rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e5e7eb;
    }

    /* Home Page Cards */
    .feature-card {
        background: #ffffff;
        padding: 2rem;
        border-radius: 16px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        margin-bottom: 1.5rem;
        transition: all 0.2s ease;
        height: 100%;
    }
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 20px -5px rgba(0, 0, 0, 0.1);
        border-color: #d1d5db;
    }
    .feature-card h3 {
        color: #111827;
        margin-top: 0;
        margin-bottom: 1rem;
        font-weight: 700;
    }
    .feature-card p {
        color: #6b7280;
        line-height: 1.6;
        margin: 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    try:
        regressor = joblib.load('models/ats_scorer.pkl')
        classifier = joblib.load('models/ats_classifier.pkl')
        return regressor, classifier
    except FileNotFoundError:
        return None, None

def plot_gauge(score):
    if score >= 75:
        bar_color = "#10b981" # Green
    elif score >= 50:
        bar_color = "#f59e0b" # Yellow
    else:
        bar_color = "#ef4444" # Red
        
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={'font': {'size': 50, 'color': '#111827', 'family': 'Plus Jakarta Sans'}},
        domain={'x': [0, 1], 'y': [0, 1]},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#e5e7eb", 'tickfont': {'color': '#9ca3af'}},
            'bar': {'color': bar_color, 'thickness': 0.25},
            'bgcolor': "#f9fafb",
            'borderwidth': 0,
            'steps': [
                {'range': [0, 100], 'color': '#f3f4f6'}
            ],
        }
    ))
    
    fig.update_layout(
        height=280, 
        margin=dict(l=20, r=20, t=30, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'family': "Plus Jakarta Sans"}
    )
    return fig

def show_home():
    st.markdown("<div class='app-title'>Welcome to ATS Resume Analyzer</div>", unsafe_allow_html=True)
    st.markdown("<div class='app-subtitle'>Your ultimate AI-powered tool to beat Applicant Tracking Systems and land your dream job.</div>", unsafe_allow_html=True)
    
    col_img1, col_img2, col_img3 = st.columns([1, 4, 1])
    with col_img2:
        st.image("https://images.unsplash.com/photo-1586281380349-632531db7ed4?ixlib=rb-1.2.1&auto=format&fit=crop&w=1200&q=80", use_container_width=True)
    
    st.markdown("<br><div class='section-header' style='text-align:center;'>Why use this tool?</div><br>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class='feature-card'>
            <h3>🎯 AI Scoring</h3>
            <p>Get a quantifiable score from 0-100 indicating how well your resume matches standard ATS criteria, powered by our custom Random Forest Machine Learning model.</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
        <div class='feature-card'>
            <h3>🔑 Keyword Matching</h3>
            <p>Paste a specific job description to instantly see which critical keywords you're missing, and which ones you've successfully included in your resume.</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown("""
        <div class='feature-card'>
            <h3>📈 Improvement Feedback</h3>
            <p>Receive concrete, actionable insights on how to improve your resume structure, readability, and content tailored to ML analysis in real-time.</p>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    st.markdown("<div style='text-align: center; margin-top:2rem;'><p style='font-size:1.1rem; color:#4b5563;'>Ready to analyze your resume? Navigate to the <strong>Resume Analyzer</strong> tab in the sidebar!</p></div>", unsafe_allow_html=True)


def show_analyzer():
    st.markdown("<div class='app-title'>Resume Analyzer</div>", unsafe_allow_html=True)
    st.markdown("<div class='app-subtitle'>Upload your resume and an optional job description for a comprehensive AI evaluation.</div>", unsafe_allow_html=True)
    
    regressor, classifier = load_models()
    if not regressor:
        st.error("Model files missing. Please ensure models are trained in the 'models/' directory.")
        st.stop()
    
    # Input Area Setup
    col1, col2 = st.columns([1.2, 1], gap="large")
    
    with col1:
        st.markdown("<div style='font-weight: 600; font-size:1.1rem; color:#374151; margin-bottom: 0.5rem;'>Upload your resume (PDF/DOCX)</div>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader("", type=['pdf', 'docx'], label_visibility="collapsed")
        
    with col2:
        st.markdown("<div style='font-weight: 600; font-size:1.1rem; color:#374151; margin-bottom: 0.5rem;'>Target Job Description (Optional)</div>", unsafe_allow_html=True)
        job_description = st.text_area("", height=140, placeholder="Paste the job description here to enable Keyword Matching...", label_visibility="collapsed")
        
    analyze_btn = st.button("Evaluate Resume ✨", type="primary")
    
    if analyze_btn:
        if not uploaded_file:
            st.warning("Please upload a resume first to begin analysis.")
            return
            
        with st.spinner("Analyzing text and evaluating advanced ML features..."):
            # Text Extraction
            if uploaded_file.name.endswith('.pdf'):
                resume_text = extract_text_from_pdf(uploaded_file)
            else:
                resume_text = extract_text_from_docx(uploaded_file)
                
            if not resume_text.strip():
                st.error("No valid text could be extracted from this document.")
                return
                
            # ML Feature Extraction
            features, matched_kw, missing_kw, verbs = extract_features(resume_text, job_description)
            feature_vector = pd.DataFrame([features])
            
            predicted_score = float(regressor.predict(feature_vector)[0])
            predicted_class = classifier.predict(feature_vector)[0]
            
            st.markdown("---")
            
            # --- Results Area ---
            res_col1, res_col2 = st.columns([1, 1.2], gap="large")
            
            with res_col1:
                st.markdown("<div class='section-header'>Overall Status</div>", unsafe_allow_html=True)
                st.plotly_chart(plot_gauge(predicted_score), use_container_width=True)
                
                st.markdown(f"""
                    <div class='score-card'>
                        <div class='metric-label'>Resume Classification</div>
                        <div class='metric-value'>{predicted_class}</div>
                    </div>
                """, unsafe_allow_html=True)
                
            with res_col2:
                st.markdown("<div class='section-header'>Core Context Metrics</div>", unsafe_allow_html=True)
                
                # Metrics grid using Streamlit native metrics, but styled lightly
                m1, m2 = st.columns(2)
                m1.metric(label="Action Verbs Extracted", value=len(verbs), delta="Aim for 15+" if len(verbs) < 15 else "Excellent", delta_color="normal" if len(verbs)>=15 else "inverse")
                m2.metric(label="Readability (Flesch Score)", value=round(features['readability_score'], 1), delta="Ideal: 50-80")
                
                st.markdown("<br/>", unsafe_allow_html=True)
                
                m3, m4, m5 = st.columns(3)
                m3.metric(label="Education Section", value="Present" if features['has_education'] else "Missing")
                m4.metric(label="Experience Section", value="Present" if features['has_experience'] else "Missing")
                m5.metric(label="Skills Section", value="Present" if features['has_skills'] else "Missing")
                
                st.info(f"**Document Insights**: We processed exactly **{features['resume_length']} words** from your resume. Ensure that your resume is rich but remains concise.", icon="📝")

            
            # --- Insights Area ---
            st.markdown("<div class='section-header'>Actionable Improvement Plan</div>", unsafe_allow_html=True)
            
            st.markdown("### 1. Detailed Structural & Content Suggestions")
            st.markdown("Below is a comprehensive breakdown of areas where your resume structure can be optimized for both ATS algorithms and human recruiters.")
            
            suggestions = []
            if not features.get('has_experience', True):
                suggestions.append({
                    "title": "Add a Clear Experience Section",
                    "desc": "Your resume is missing a recognizable **'Experience'** or **'Work History'** section. ATS parsers explicitly look for these headers to map your career trajectory.\n\n**🎯 How to improve:**\n- Create a section titled explicitly as **Professional Experience** or **Work Experience**.\n- List your roles in reverse-chronological order.\n- Use the **STAR method** (Situation, Task, Action, Result) for bullet points to highlight quantifiable achievements rather than just listing daily responsibilities."
                })
            if not features.get('has_skills', True):
                suggestions.append({
                    "title": "Include a Dedicated Skills Section",
                    "desc": "We couldn't detect a distinct **'Skills'** section. This is the #1 place ATS algorithms look for exact keyword matches.\n\n**🎯 How to improve:**\n- Add a section titled **Skills** or **Core Competencies**.\n- Group your skills into categories (e.g., *Programming Languages, Frameworks, Cloud Tools*) to make it highly readable.\n- Ensure you use the exact spelling and phrasing found in the target job description (e.g., if they ask for 'React.js', write 'React.js' instead of just 'React')."
                })
            if not features.get('has_education', True):
                suggestions.append({
                    "title": "Explicitly Label Your Education",
                    "desc": "The **'Education'** section was not clearly identified. Many roles have hard educational requirements that the ATS will strictly filter for.\n\n**🎯 How to improve:**\n- Ensure you have a section clearly named **Education**.\n- Include your degree, major, university name, and graduation year.\n- If you have relevant coursework, certifications, or honors, include those briefly beneath your degree."
                })
            if len(verbs) < 15:
                suggestions.append({
                    "title": "Increase High-Impact Action Verbs",
                    "desc": f"We detected only **{len(verbs)} action verbs**. High-impact resumes use strong, active language to describe accomplishments. ATS algorithms often favor active language as an indicator of leadership and execution capability.\n\n**🎯 How to improve:**\n- Start *every* bullet point under your experience section with a strong action verb.\n- Instead of passive phrases like 'Responsible for managing a team', use active framing: **'Spearheaded a team of 5...'**\n- Incorporate powerful verbs like *Orchestrated, Architected, Streamlined, Mentored, or Accelerated*."
                })
            
            length = features.get('resume_length', 0)
            if length < 300:
                suggestions.append({
                    "title": "Expand Your Content (Too Short)",
                    "desc": f"Your resume contains only **{length} words**, which is quite brief. A sparse resume might not contain enough context or keywords to pass ATS density thresholds.\n\n**🎯 How to improve:**\n- Expand on your key projects. What problem did you solve? What technologies did you use?\n- Add a **Professional Summary** at the top (3-4 sentences detailing your core value proposition).\n- Elaborate on the *business impact* of your work using metrics, percentages, and dollar amounts."
                })
            elif length > 1000:
                suggestions.append({
                    "title": "Condense Your Content (Too Long)",
                    "desc": f"Your resume contains **{length} words**, which is generally too dense and may span past 2 pages. While ATS systems can parse long documents, human recruiters will likely skim or skip dense text walls.\n\n**🎯 How to improve:**\n- Remove outdated or irrelevant experiences (typically anything older than 10-15 years).\n- Trim down long paragraphs into punchy 1-2 line bullet points.\n- Cut out filler words and focus strictly on your most impressive, relevant achievements."
                })
            
            readability = features.get('readability_score', 60)
            if readability < 30:
                suggestions.append({
                    "title": "Improve Readability (Too Complex)",
                    "desc": f"Your readability score is {readability:.1f} (Very Difficult). While technical terms are necessary, overly complex sentence structures can confuse both the ATS parser and human readers.\n\n**🎯 How to improve:**\n- Break long, convoluted sentences into shorter, digestible ones.\n- Use bullet points generously instead of dense paragraphs.\n- Ensure you are not overusing jargon where simple, direct terms would suffice."
                })

            if suggestions:
                for s in suggestions:
                    with st.expander(f"⚠️ **{s['title']}**", expanded=True):
                        st.markdown(s['desc'])
            else:
                st.success("Your resume structure looks fantastic! No major structural warnings detected. Focus entirely on keyword matching.", icon="✅")

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("### 2. Keyword & Job Fit Analysis")
            if not job_description:
                st.info("Provide a **Job Description** in the input area above to receive an in-depth keyword gap analysis and optimization guide.", icon="💡")
            else:
                kw_col1, kw_col2 = st.columns(2)
                with kw_col1:
                    st.markdown("#### 🚨 Missing Keywords to Add")
                    st.markdown("These are terms heavily featured in the Job Description that we **couldn't find** in your resume. ATS systems will penalize your score if these are absent.\n\n**💡 How to improve:** Organically weave these exact terms into your Experience bullets or add them directly to your Skills section.")
                    if missing_kw:
                        missing_tags = "<div class='tags-container'>" + "".join([f"<span class='tag tag-missing'>{k}</span>" for k in missing_kw[:20]]) + "</div>"
                        st.markdown(missing_tags, unsafe_allow_html=True)
                    else:
                        st.success("Excellent! You've matched all identifiable critical keywords from the job description.", icon="🚀")
                        
                with kw_col2:
                    st.markdown("#### ✅ Successfully Matched")
                    st.markdown("You successfully included these critical terms. The ATS algorithm will boost your relevancy score for these matches.\n\n**💡 How to improve further:** Ensure these skills are tied to quantifiable achievements in your work history, rather than just isolated in a skills bank.")
                    if matched_kw:
                        matched_tags = "<div class='tags-container'>" + "".join([f"<span class='tag tag-matched'>{k}</span>" for k in matched_kw[:20]]) + "</div>"
                        st.markdown(matched_tags, unsafe_allow_html=True)
                    else:
                        st.error("No keyword overlap detected. Please rewrite to align closely with the target job.", icon="❌")

def main():
    # Sidebar navigation setup
    st.sidebar.markdown("<h2 style='text-align: center; color: #111827;'>Navigation</h2>", unsafe_allow_html=True)
    st.sidebar.markdown("---")
    
    menu = ["Home", "Resume Analyzer"]
    choice = st.sidebar.radio("Pages", menu, label_visibility="collapsed")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
        <div style="font-size: 0.85rem; color: #6b7280; text-align: center; margin-top: 2rem;">
            <p><strong>ATS Resume Analyzer v1.0</strong><br>
            Empowering your career journey.</p>
        </div>
    """, unsafe_allow_html=True)
    
    if choice == "Home":
        show_home()
    elif choice == "Resume Analyzer":
        show_analyzer()

if __name__ == "__main__":
    main()
