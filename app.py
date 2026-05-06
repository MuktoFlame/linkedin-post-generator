"""
Streamlit UI for the AI-Powered LinkedIn Post Generator.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from linkedin_post_generator import generate_linkedin_post

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI LinkedIn Post Generator",
    page_icon="✍️",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS – clean, modern look
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .main { background-color: #f7f9fc; }
        .stButton>button {
            background: linear-gradient(90deg, #0a66c2 0%, #1e88e5 100%);
            color: white;
            font-weight: 600;
            border: 0;
            border-radius: 8px;
            padding: 0.6rem 1.2rem;
        }
        .stButton>button:hover { filter: brightness(1.05); }
        .post-card {
            background: white;
            border: 1px solid #e1e4e8;
            border-radius: 12px;
            padding: 1.5rem 1.75rem;
            box-shadow: 0 4px 14px rgba(0,0,0,0.04);
            white-space: pre-wrap;
            font-family: 'Segoe UI', system-ui, sans-serif;
            line-height: 1.55;
            color: #1d1d1f;
        }
        .badge {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 6px;
        }
        .badge-tech    { background:#e0f2fe; color:#0369a1; }
        .badge-general { background:#fef3c7; color:#92400e; }
        .small-caps   { font-size: 0.78rem; letter-spacing: 0.04em;
                        color:#64748b; text-transform: uppercase; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("AI-Powered LinkedIn Post Generator")
st.caption(
    "LangChain + LangGraph agent with conditional routing • "
    "Tech Writer / General Writer hand-off • multilingual"
)

# ---------------------------------------------------------------------------
# Sidebar – about & instructions
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("About")
    st.markdown(
        """
        This tool uses a **multi-agent workflow**:

        1. **Router Agent** classifies your topic → `tech` or `general`
        2. **Conditional handover** to the right writer:
           - 🧠 **Tech Writer Agent**
           - ✍️ **General Writer Agent**
        3. Final post is **2-4 short paragraphs**, professional tone,
           and ends with a thoughtful question / CTA — in **your language**.
        """
    )
    st.divider()
    st.markdown("Built with LangChain")

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
LANGUAGES = [
    "English",
    "Bengali",
    "Spanish",
    "Hindi",
    "French",
    "German",
    "Arabic",
    "Portuguese",
    "Japanese",
    "Chinese",
]

with st.form("post_form"):
    col1, col2 = st.columns([2, 1])
    with col1:
        topic = st.text_input(
            "Topic",
            placeholder="e.g. AI in Healthcare, Remote Work Productivity",
        )
    with col2:
        language = st.selectbox("Language", LANGUAGES, index=0)

    submitted = st.form_submit_button("Generate LinkedIn Post")

# ---------------------------------------------------------------------------
# Generate
# ---------------------------------------------------------------------------
if submitted:
    if not topic.strip():
        st.error("Please enter a topic.")
        st.stop()

    with st.spinner("Routing topic and drafting your post..."):
        try:
            result = generate_linkedin_post(topic=topic, language=language)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Generation failed: {exc}")
            st.stop()

    # Routing summary
    badge_class = (
        "badge-tech" if result["category"] == "tech" else "badge-general"
    )
    st.markdown(
        f"""
        <div style="margin: 0.5rem 0 1rem 0;">
            <span class="badge {badge_class}">
                {result['category'].upper()}
            </span>
            <span class="small-caps">routed to {result['agent']}</span>
        </div>
        <div class="small-caps" style="margin-bottom:1rem;">
            Router reasoning: <i>{result['reasoning']}</i>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Final post
    st.subheader("Your LinkedIn Post")
    st.markdown(
        f"<div class='post-card'>{result['post']}</div>", unsafe_allow_html=True
    )

    st.download_button(
        label="Download as .txt",
        data=result["post"],
        file_name=f"linkedin_post_{result['category']}.txt",
        mime="text/plain",
    )
