import streamlit as st
import requests
import json
import time
from typing import Dict, Any

# Configuration
API_BASE_URL = "http://localhost:8000"

# Page config
st.set_page_config(
    page_title="AI Market Analyst Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)


def call_api(endpoint: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Make API call to FastAPI backend."""
    try:
        response = requests.post(
            f"{API_BASE_URL}{endpoint}",
            json=data,
            timeout=60
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {str(e)}")
        return None


def display_sidebar():
    """Display sidebar with stats and info."""
    with st.sidebar:
        st.title("📊 Dashboard Info")
        
        st.markdown("### Current Mode")
        mode = st.session_state.get('current_mode', 'QA')
        st.info(f"**{mode}**")
        
        # API Status
        try:
            health_response = requests.get(f"{API_BASE_URL}/health", timeout=5)
            if health_response.status_code == 200:
                st.success("✅ API Connected")
            else:
                st.error("❌ API Error")
        except:
            st.error("❌ API Not Available")
            st.info("Make sure FastAPI is running on port 8000")
        
        st.markdown("---")
        st.markdown("### 📖 About")
        st.markdown("""
        **AI Market Analyst Agent**
        
        Powered by:
        - 🧠 Gemini 2.5 Flash/Pro
        - 🔍 Pinecone Vector DB
        - 📊 Sentence Transformers
        
        Features:
        - Q&A over documents
        - Market summaries
        - Structured extraction
        - Auto-routing
        """)


def qa_tab():
    """Q&A Tab."""
    st.header("🧠 Ask Questions")
    st.markdown("Ask factual questions about the market research report.")
    
    question = st.text_input(
        "Enter your question:",
        placeholder="e.g., What is Innovate Inc.'s current market share?",
        key="qa_question"
    )
    
    top_k = st.slider("Number of chunks to retrieve:", 1, 20, 5, key="qa_top_k")
    
    if st.button("🔍 Get Answer", key="qa_button"):
        if not question:
            st.warning("Please enter a question.")
            return
        
        with st.spinner("Retrieving and generating answer..."):
            start_time = time.time()
            response = call_api("/qa", {
                "question": question,
                "top_k": top_k
            })
            elapsed_time = time.time() - start_time
        
        if response:
            st.session_state['qa_latency'] = elapsed_time
            
            st.markdown("### 💡 Answer")
            st.write(response.get('answer', 'No answer generated'))
            
            st.markdown("### 📚 Sources")
            sources = response.get('sources', [])
            if sources:
                for i, source in enumerate(sources, 1):
                    with st.expander(f"Source {i} (Score: {source.get('score', 0):.3f})"):
                        st.text(source.get('text', ''))
            else:
                st.info("No sources retrieved.")
            
            # Display latency
            st.sidebar.metric("Response Time", f"{elapsed_time:.2f}s")


def summary_tab():
    """Summary Tab."""
    st.header("📊 Market Summary")
    st.markdown("Generate comprehensive market research summary.")
    
    top_k = st.slider("Number of chunks to retrieve:", 5, 50, 10, key="summary_top_k")
    
    if st.button("📝 Generate Summary", key="summary_button"):
        with st.spinner("Generating comprehensive summary..."):
            start_time = time.time()
            response = call_api("/summary", {
                "top_k": top_k
            })
            elapsed_time = time.time() - start_time
        
        if response:
            st.session_state['summary_latency'] = elapsed_time
            
            summary = response.get('summary', 'No summary generated')
            st.markdown("### 📋 Summary")
            st.markdown(summary)
            
            # Display latency
            st.sidebar.metric("Response Time", f"{elapsed_time:.2f}s")


def extract_tab():
    """Extract Tab."""
    st.header("🧾 Structured Extract")
    st.markdown("Extract structured JSON data from the report.")
    
    if st.button("🔧 Extract Data", key="extract_button"):
        with st.spinner("Extracting structured data..."):
            start_time = time.time()
            response = call_api("/extract", {})
            elapsed_time = time.time() - start_time
        
        if response:
            st.session_state['extract_latency'] = elapsed_time
            
            data = response.get('data', {})
            
            st.markdown("### 📊 Extracted Data")
            
            # Display as formatted JSON
            st.json(data)
            
            # Also display in a more readable format
            st.markdown("### 📋 Formatted View")
            
            if 'company' in data:
                st.metric("Company", data.get('company', 'N/A'))
            if 'product' in data:
                st.metric("Product", data.get('product', 'N/A'))
            if 'market_size_usd_billion' in data:
                st.metric("Market Size (USD Billion)", data.get('market_size_usd_billion', 0))
            if 'current_market_share_percent' in data:
                st.metric("Market Share (%)", data.get('current_market_share_percent', 0))
            
            if 'competitors' in data and data['competitors']:
                st.markdown("#### 🏢 Competitors")
                for comp in data['competitors']:
                    st.write(f"**{comp.get('name', 'Unknown')}**: {comp.get('market_share_percent', 0)}%")
                    if comp.get('notes'):
                        st.caption(comp['notes'])
            
            if 'strengths' in data:
                st.markdown("#### ✅ Strengths")
                for strength in data['strengths']:
                    st.write(f"- {strength}")
            
            if 'weaknesses' in data:
                st.markdown("#### ⚠️ Weaknesses")
                for weakness in data['weaknesses']:
                    st.write(f"- {weakness}")
            
            if 'opportunities' in data:
                st.markdown("#### 🚀 Opportunities")
                for opp in data['opportunities']:
                    st.write(f"- {opp}")
            
            if 'threats' in data:
                st.markdown("#### ⚠️ Threats")
                for threat in data['threats']:
                    st.write(f"- {threat}")
            
            if 'conclusion' in data:
                st.markdown("#### 📝 Conclusion")
                st.write(data['conclusion'])
            
            # Display latency
            st.sidebar.metric("Response Time", f"{elapsed_time:.2f}s")


def auto_mode_tab():
    """Auto Mode Tab."""
    st.header("🤖 Auto Mode")
    st.markdown("Ask any question - the system will automatically route it to the best endpoint.")
    
    query = st.text_input(
        "Enter your query:",
        placeholder="e.g., Give me the competitors and their shares",
        key="auto_query"
    )
    
    if st.button("🚀 Process Query", key="auto_button"):
        if not query:
            st.warning("Please enter a query.")
            return
        
        with st.spinner("Analyzing query and routing..."):
            start_time = time.time()
            response = call_api("/route", {
                "query": query
            })
            elapsed_time = time.time() - start_time
        
        if response:
            route = response.get('route', 'UNKNOWN')
            result = response.get('result', {})
            
            st.session_state['auto_latency'] = elapsed_time
            st.session_state['auto_route'] = route
            
            st.markdown("### 🎯 Detected Intent")
            route_colors = {
                "QA": "🔵",
                "SUMMARY": "🟢",
                "EXTRACT": "🟡"
            }
            st.info(f"{route_colors.get(route, '⚪')} **{route}**")
            
            st.markdown("### 📄 Result")
            
            if route == "QA":
                if 'answer' in result:
                    st.write(result['answer'])
                if 'sources' in result and result['sources']:
                    with st.expander("View Sources"):
                        for i, source in enumerate(result['sources'], 1):
                            st.text(f"Source {i}: {source.get('text', '')[:200]}...")
            
            elif route == "SUMMARY":
                if 'summary' in result:
                    st.markdown(result['summary'])
            
            elif route == "EXTRACT":
                if 'data' in result:
                    st.json(result['data'])
            
            # Display latency
            st.sidebar.metric("Response Time", f"{elapsed_time:.2f}s")


def main():
    """Main application."""
    # Header
    st.markdown('<div class="main-header">📊 AI Market Analyst Dashboard</div>', unsafe_allow_html=True)
    
    # Sidebar
    display_sidebar()
    
    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🧠 Ask Questions",
        "📊 Market Summary",
        "🧾 Structured Extract",
        "🤖 Auto Mode"
    ])
    
    with tab1:
        qa_tab()
        st.session_state['current_mode'] = 'QA'
    
    with tab2:
        summary_tab()
        st.session_state['current_mode'] = 'SUMMARY'
    
    with tab3:
        extract_tab()
        st.session_state['current_mode'] = 'EXTRACT'
    
    with tab4:
        auto_mode_tab()
        st.session_state['current_mode'] = 'AUTO'


if __name__ == "__main__":
    main()

