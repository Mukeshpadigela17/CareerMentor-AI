import os
import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="CareerMentor AI", page_icon="🧭")
st.title("🧭 CareerMentor AI")
st.caption("Career exploration and learning-roadmap assistant — guidance, not a job guarantee.")
model_path = os.getenv("CAREERMENTOR_MODEL")
if not model_path:
    st.info("Demo preview: set CAREERMENTOR_MODEL to a trained local model directory to enable generation.")
    st.markdown("**Example questions**")
    st.write("- Which entry-level roles fit Python and SQL?")
    st.write("- Create a 30-day Java backend learning plan.")
    st.write("- Help me identify skill gaps for a junior data analyst role.")
else:
    @st.cache_resource
    def load_pipe(path):
        return pipeline("text-generation", model=path, tokenizer=path, device_map="auto")
    generator = load_pipe(model_path)
    question = st.text_area("What career question can I help with?")
    context = st.text_area("Optional context (avoid personal identifiers)")
    if st.button("Get guidance", type="primary") and question.strip():
        prompt = (
            "You are CareerMentor AI. Give practical, honest and inclusive career guidance. "
            "Do not guarantee employment or invent credentials.\n"
            f"Question: {question}\nContext: {context}\nAnswer:"
        )
        result = generator(prompt, max_new_tokens=350, do_sample=False)
        st.write(result[0]["generated_text"][len(prompt):].strip())
st.warning("Verify current role requirements, salaries, certifications, and legal/immigration matters with authoritative sources.")
