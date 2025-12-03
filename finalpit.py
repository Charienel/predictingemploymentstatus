import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ==========================================
# 🎨 1. PAGE CONFIGURATION & VIBRANT STYLING
# ==========================================
st.set_page_config(
    page_title="CareerPath AI",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS (MODERN & COLORFUL) ---
st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&family=Inter:wght@400;500&display=swap');
    
    /* General Settings */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #fdfdfd;
        color: #333;
    }
    
    /* 1. THE HERO HEADER (Gradient Text) */
    .main-header {
        font-family: 'Poppins', sans-serif;
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(to right, #6a11cb 0%, #2575fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.1;
        margin-bottom: 0.2rem;
    }
    
    .sub-header {
        font-family: 'Inter', sans-serif;
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2.5rem;
        font-weight: 400;
    }

    /* 2. RESULT CARDS (Glassmorphism Style) */
    .result-card {
        padding: 2.5rem;
        border-radius: 24px;
        text-align: center;
        margin-top: 1rem;
        margin-bottom: 2rem;
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
    }
    .result-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 35px rgba(0,0,0,0.1);
    }
    
    /* Employed: Fresh Mint/Teal Gradient */
    .employed-card {
        background: linear-gradient(135deg, #d4fc79 0%, #96e6a1 100%);
        color: #1e5631;
        box-shadow: 0 10px 25px rgba(150, 230, 161, 0.4);
        border: none;
    }
    
    /* Unemployed: Soft Salmon/Orange Gradient */
    .unemployed-card {
        background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 99%, #fecfef 100%);
        color: #882d33;
        box-shadow: 0 10px 25px rgba(255, 154, 158, 0.4);
        border: none;
    }
    
    .card-title {
        font-family: 'Poppins', sans-serif;
        font-weight: 700;
        font-size: 2rem;
        margin-bottom: 0.5rem;
    }

    /* 3. INSIGHTS SECTION */
    .insight-item {
        margin-bottom: 1.5rem;
        padding-left: 1rem;
        border-left: 4px solid #eee;
        transition: 0.2s;
    }
    .insight-item:hover {
        border-left: 4px solid #6a11cb;
        background-color: #f8f9fa;
    }
    .insight-title {
        font-weight: 700;
        color: #2c3e50;
        font-family: 'Poppins', sans-serif;
    }
    .insight-text {
        font-size: 0.95rem;
        color: #555;
    }

    /* Hide Streamlit Clutter */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Button Styling */
    div.stButton > button {
        border-radius: 12px;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 🧠 2. LOAD TRAINED MODEL
# ==========================================
@st.cache_resource
def load_model():
    try:
        with open('graduate_model.pkl', 'rb') as f:
            data = pickle.load(f)
        return data
    except FileNotFoundError:
        return None

data = load_model()

# Safety Encoder
def safe_encode(encoder, value):
    try:
        return encoder.transform([value])[0]
    except ValueError:
        return encoder.transform([encoder.classes_[0]])[0]

# ==========================================
# 📝 3. SIDEBAR LOGIC (INPUTS)
# ==========================================
def render_sidebar_inputs(data):
    """Renders the sidebar widgets and returns the input dictionary."""
    encoders = data['encoders']
    gwa_map = data['gwa_map']
    income_map = data['income_map']
    
    inputs = {}
    
    with st.sidebar:
        st.markdown("### 👤 Candidate Profile")
        st.write("Configuring profile details...")
        
        # --- EDUCATION STATUS ---
        st.info("🎓 Education Level")
        edu_status = st.selectbox(
            "Select Status",
            ["College Graduate", "High School / Undergraduate / Vocational"],
            label_visibility="collapsed"
        )
        inputs['edu_status'] = edu_status

        st.divider()

        # Group 1: Demographics
        with st.expander("📝 Personal Details", expanded=True):
            inputs['age'] = st.selectbox("Age Group", sorted(encoders['Age'].classes_))
            inputs['gender'] = st.selectbox("Gender", sorted(encoders['Gender'].classes_))
            inputs['civil_status'] = st.selectbox("Civil Status", sorted(encoders['Civil Status'].classes_))
            inputs['income_input'] = st.selectbox("Family Income", list(income_map.keys()))

        # Group 2: Academics (CONDITIONAL)
        if edu_status == "College Graduate":
            with st.expander("📚 Academic History", expanded=True):
                inputs['university'] = st.selectbox("University", sorted(encoders['Name of University'].classes_))
                inputs['degree_cat'] = st.selectbox("Degree Category", sorted(encoders['Degree_Category'].classes_))
                inputs['gwa_input'] = st.selectbox("GWA (Grades)", list(gwa_map.keys()))
                inputs['grad_year'] = st.number_input("Year Graduated", min_value=2018, max_value=2025, value=2024)
                inputs['honors'] = st.selectbox("Graduated with Honors?", ['No', 'Yes'])
        else:
            # Defaults for Non-Graduates
            inputs['university'] = "Other" 
            inputs['degree_cat'] = "Other"
            inputs['gwa_input'] = list(gwa_map.keys())[2] 
            inputs['grad_year'] = 2024
            inputs['honors'] = "No"

        # Group 3: Experience & Strategy
        with st.expander("💼 Experience & Skills", expanded=True):
            intern_label = "Internship Experience?" if edu_status == "College Graduate" else "Work Experience / OJT?"
            inputs['internship'] = st.selectbox(intern_label, ['No', 'Yes'])
            
            rel_label = "Related to Course?" if edu_status == "College Graduate" else "Related to Target Job?"
            inputs['int_related'] = st.selectbox(rel_label, ['No', 'Yes'])
            
            inputs['training'] = st.selectbox("Job-Related Trainings / Seminars?", ['No', 'Yes'])
            inputs['search_method'] = st.selectbox("Main Job Search Method", sorted(encoders['Main job search method used after graduation'].classes_))
            inputs['civil_service'] = st.selectbox("Civil Service Passer?", sorted(encoders['Are you a Civil Service Exam Passer?'].classes_))
        
        st.markdown("---")
        # Styled Predict Button
        if st.button("🚀 Analyze Employability", type="primary", use_container_width=True):
             pass 

    return inputs

# ==========================================
# 🏠 4. MAIN LAYOUT & LOGIC
# ==========================================

if data is None:
    st.error("⚠️ Model file not found. Please upload 'graduate_model.pkl'.")
    st.stop()

# Always render inputs
user_inputs = render_sidebar_inputs(data)

# Layout: Main (Left) and Insights (Right)
col1, col2 = st.columns([1.8, 1], gap="large")

# --- LEFT COLUMN: APP ---
with col1:
    st.markdown('<div class="main-header">CareerPath AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Advanced workforce analytics & prediction engine.</div>', unsafe_allow_html=True)

    if user_inputs:
        # Prepare Data
        encoders = data['encoders']
        gwa_map = data['gwa_map']
        income_map = data['income_map']
        
        gwa_val = gwa_map[user_inputs['gwa_input']]
        income_val = income_map[user_inputs['income_input']]
        
        final_input = {
            'Age': safe_encode(encoders['Age'], user_inputs['age']),
            'Gender': safe_encode(encoders['Gender'], user_inputs['gender']),
            'Civil Status': safe_encode(encoders['Civil Status'], user_inputs['civil_status']),
            'Name of University': safe_encode(encoders['Name of University'], user_inputs['university']),
            'Degree_Category': safe_encode(encoders['Degree_Category'], user_inputs['degree_cat']),
            'GWA_Code': gwa_val,
            'Income_Code': income_val,
            'What year did you graduate?': user_inputs['grad_year'],
            'Did you graduate with honors?': safe_encode(encoders['Did you graduate with honors?'], user_inputs['honors']),
            'Did you have internship or on-the-job training experience?': safe_encode(encoders['Did you have internship or on-the-job training experience?'], user_inputs['internship']),
            'Was your internship related to your course?': safe_encode(encoders['Was your internship related to your course?'], user_inputs['int_related']),
            'Have you attended any job-related training, seminar, or certification?': safe_encode(encoders['Have you attended any job-related training, seminar, or certification?'], user_inputs['training']),
            'Main job search method used after graduation': safe_encode(encoders['Main job search method used after graduation'], user_inputs['search_method']),
            'Are you a Civil Service Exam Passer?': safe_encode(encoders['Are you a Civil Service Exam Passer?'], user_inputs['civil_service'])
        }
        
        features = [list(final_input.values())]
        model = data['model']
        
        # Prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]
        confidence = np.max(probability) * 100

        # RESULT CARDS
        if prediction == 1:
            st.markdown(f"""
                <div class="result-card employed-card">
                    <div class="card-title">🎉 Likely Employed</div>
                    <p>High probability of employment success detected.</p>
                </div>
            """, unsafe_allow_html=True)
            
            st.caption("AI Confidence Level")
            st.progress(int(confidence))
            st.markdown(f"**{confidence:.1f}%** Confidence")
            
        else:
            st.markdown(f"""
                <div class="result-card unemployed-card">
                    <div class="card-title">📉 High Risk</div>
                    <p>This profile may face significant challenges in the job market.</p>
                </div>
            """, unsafe_allow_html=True)
            
            st.caption("AI Confidence Level")
            st.progress(int(confidence))
            st.markdown(f"**{confidence:.1f}%** Confidence")

# --- RIGHT COLUMN: INSIGHTS (NO BOX!) ---
with col2:
    st.markdown("### 📊 Market Intelligence")
    st.markdown("<br>", unsafe_allow_html=True)

    # 1. Insight Item
    st.markdown("""
    <div class="insight-item">
        <div class="insight-title">⚡ Skill Certification</div>
        <div class="insight-text">Candidates with <b>Job-Related Trainings</b> are <b>3x more likely</b> to be hired than those with high grades but no extra training.</div>
    </div>
    """, unsafe_allow_html=True)

    # 2. Insight Item
    st.markdown("""
    <div class="insight-item">
        <div class="insight-title">📍 Search Strategy</div>
        <div class="insight-text"><b>Walk-ins</b> and <b>PESO Referrals</b> currently have higher success rates for fresh grads compared to passive online applications.</div>
    </div>
    """, unsafe_allow_html=True)
    
    # 3. Insight Item
    st.markdown("""
    <div class="insight-item">
        <div class="insight-title">🏛️ Government Advantage</div>
        <div class="insight-text">Passing the <b>Civil Service Exam</b> drastically reduces unemployment risk by opening public sector opportunities.</div>
    </div>
    """, unsafe_allow_html=True)

    # Chart (Clean, no background)
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Historical Placement Rate**")
    
    # Simple clean chart
    chart_df = pd.DataFrame({
        "Status": ["Employed", "Unemployed"],
        "Percentage": [82, 18]
    })
    st.bar_chart(chart_df.set_index("Status"), color=["#2575fc"])