import streamlit as st
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
import time

load_dotenv()

# Page Configuration
st.set_page_config(
    page_title="🎬 Movie Analyzer",
    page_icon="🎥",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#141E30,#243B55);
}

.main-title {
    text-align:center;
    font-size:55px;
    font-weight:bold;
    color:white;
    animation: fadeIn 2s;
}

.subtitle {
    text-align:center;
    color:#dcdcdc;
    font-size:20px;
    margin-bottom:30px;
}

.card {
    background: rgba(255,255,255,0.1);
    backdrop-filter: blur(15px);
    border-radius:20px;
    padding:20px;
    color:white;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.4);
}

@keyframes fadeIn {
    from {
        opacity:0;
        transform: translateY(-30px);
    }
    to {
        opacity:1;
        transform: translateY(0px);
    }
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    "<h1 class='main-title'>🎬 AI Movie Analyzer</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p class='subtitle'>Extract movie details using Mistral AI</p>",
    unsafe_allow_html=True
)

# Model
model = ChatMistralAI(model="mistral-small-2506")

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a movie information extraction assistant.

        Rules:
        - If information is unavailable, write 'Not Mentioned'.
        - Provide structured output.
        """
    ),
    (
        "human",
        """
        Extract:

        - Movie Name
        - Release Year
        - Genre
        - Director
        - Writer
        - Producer
        - Production Company
        - Lead Cast
        - Supporting Cast
        - Plot Summary
        - Budget
        - Box Office Collection
        - Awards
        - IMDb Rating
        - Final Summary

        Movie Description:
        {paragraph}
        """
    )
])

movie_text = st.text_area(
    "🎥 Enter Movie Description",
    height=250,
    placeholder="Paste the movie description here..."
)

if st.button("🚀 Analyze Movie", use_container_width=True):

    if movie_text:

        with st.spinner("Analyzing movie information..."):
            time.sleep(2)

            final_prompt = prompt.invoke(
                {"paragraph": movie_text}
            )

            response = model.invoke(final_prompt)

        st.success("Analysis Completed!")

        st.markdown(
            f"""
            <div class='card'>
            <h3>🎞 Movie Details</h3>
            <pre style="color:white;font-size:16px;">
{response.content}
            </pre>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:
        st.warning("Please enter a movie description.")

st.markdown("---")
st.markdown(
    "<center style='color:white'>Built with ❤️ using Streamlit + Mistral AI</center>",
    unsafe_allow_html=True
)

