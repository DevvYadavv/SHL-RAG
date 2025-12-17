import streamlit as st
from src.load_data import load_jobs
from src.embed_store import build_vector_store
from src.pipeline import advanced_retrieval
from src.llm import generate_recommendation, parse_recommendation

st.set_page_config(
    page_title="SHL Assessment Recommender",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 SHL-RAG: Assessment Recommendation Engine")
st.markdown("Get personalized assessment recommendations based on your hiring needs")

# Load data
@st.cache_data
def load_assessment_data():
    return load_jobs()

df = load_assessment_data()

# Build vector store
documents = df["document"].tolist()
metadatas = df["metadata"].tolist()
collection, model = build_vector_store(documents, metadatas)

# User input
query = st.text_area(
    "📝 Enter Job Description or Hiring Requirement:",
    placeholder="E.g., We need a mid-level ML engineer with Python, deep learning, and NLP experience...",
    height=150
)

if st.button("🔍 Find Assessments", type="primary"):
    if query:
        with st.spinner("🔍 Searching for best assessments..."):
            # Retrieve relevant documents
            retrieved_docs = advanced_retrieval(query, collection, model)
            
            # Generate recommendations
            llm_response = generate_recommendation(query, retrieved_docs)
            
            # Parse response
            result = parse_recommendation(llm_response)
            
            if "error" in result:
                st.error(result["error"])
                with st.expander("See raw response"):
                    st.code(result.get("raw_response", ""))
            else:
                st.success(f"✅ Found {len(result['recommendations'])} recommended assessments")
                
                # Display recommendations
                for rec in result["recommendations"]:
                    with st.container():
                        st.markdown("---")
                        
                        # Header with rank
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.markdown(f"### 🏆 Recommendation #{rec['rank']}: {rec['role']}")
                        with col2:
                            st.metric("Match Score", f"{rec['match_score']}%")
                        
                        # Details
                        st.markdown(f"**Assessment ID:** `{rec['assessment_id']}`")
                        st.markdown(f"**Why Recommended:** {rec['why_recommended']}")
                        
                        # Matching skills
                        st.markdown("**✅ Matching Skills:**")
                        cols = st.columns(len(rec['matching_skills']))
                        for i, skill in enumerate(rec['matching_skills']):
                            cols[i].markdown(f"• {skill}")
                        
                        # Call to action
                        st.info(f"📋 {rec['call_to_action']}")
                        
                        # Assessment button
                        st.link_button(
                            f"🚀 Start {rec['assessment_id']} Assessment",
                            rec['assessment_url'],
                            type="primary",
                            use_container_width=True
                        )
                
                # Not recommended section
                if result.get("not_recommended"):
                    with st.expander("❌ Why other assessments were not recommended"):
                        for item in result["not_recommended"]:
                            st.markdown(f"**{item['role']}**: {item['reason']}")
    else:
        st.warning("Please enter a job description")

# Sidebar with info
with st.sidebar:
    st.header("📊 System Info")
    st.metric("Total Assessments", len(df))
    st.markdown("---")
    st.markdown("### How it works:")
    st.markdown("""
    1. **Enter** your job requirement
    2. **AI analyzes** available assessments
    3. **Get** top 3 recommendations
    4. **Click** to start assessment
    """)
    
    st.markdown("---")
    st.markdown("### Features:")
    st.markdown("""
    - ✅ Match scoring
    - ✅ Skill alignment
    - ✅ Direct assessment links
    - ✅ Reasoning explanation
    """)
