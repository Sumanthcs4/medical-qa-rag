# streamlit_app.py

import streamlit as st
import requests

API_URL = "http://localhost:8000"   # change in prod

# -------------------------------------------------
# Page config
# -------------------------------------------------
st.set_page_config(
    page_title="Medical QA Assistant",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Medical RAG Assistant")

st.markdown(
    """
    Ask medical questions and get answers powered by:
    • Fine-tuned Llama-2  
    • Retrieval Augmented Generation (RAG)  
    • Redis cache  
    • FastAPI backend  
    """
)

# -------------------------------------------------
# Session state (chat history)
# -------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


# -------------------------------------------------
# Display history
# -------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# -------------------------------------------------
# Ask question
# -------------------------------------------------
question = st.chat_input("Ask your medical question...")

if question:
    # show user message
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    # assistant streaming
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_text = ""

        try:
            #  streaming endpoint
            with requests.post(
                f"{API_URL}/stream",
                json={"question": question},
                stream=True,
                timeout=600
            ) as r:

                for chunk in r.iter_content(chunk_size=32):
                    if chunk:
                        token = chunk.decode()
                        full_text += token
                        placeholder.markdown(full_text + "▌")

        except Exception as e:
            full_text = f" Error: {e}"

        placeholder.markdown(full_text)

    # save answer
    st.session_state.messages.append(
        {"role": "assistant", "content": full_text}
    )


# -------------------------------------------------
# Sidebar
# -------------------------------------------------
with st.sidebar:
    st.header("System Info")

    st.write("Backend:", API_URL)

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()
