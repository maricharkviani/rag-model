import streamlit as st
from rag_agent import generate_answer, retrieve

st.set_page_config(page_title="RAG InfoHub", layout="centered")

st.title("RAG InfoHub Assistant")

with st.form("qa_form"):
    question = st.text_input("დასვი კითხვა:")
    submit = st.form_submit_button("პასუხის მიღება")

if submit:
    if question.strip() == "":
        st.warning("გთხოვ შეიყვანე კითხვა")
    else:
        with st.spinner("ვფიქრობ..."):
            answer = generate_answer(question)

        st.success("პასუხი:")
        st.write(answer)

        st.divider()
        st.subheader("Retrieval Debug")

        results = retrieve(question)

        for i, res in enumerate(results):
            st.markdown(f"### Chunk {i+1}")
            st.write(f"**წყარო:** {res['source']}")
            st.write(f"**Similarity score:** {res['score']:.4f}")
            st.write(res["chunk"][:500] + "...")
