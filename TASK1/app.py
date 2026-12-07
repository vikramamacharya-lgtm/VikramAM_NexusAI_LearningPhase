"""Streamlit interface for the NexusAI research assistant."""

import os
from zipfile import BadZipFile

import streamlit as st
from dotenv import load_dotenv
from google.genai.errors import APIError
from httpx import HTTPError

from src.generate import generate_answer
from src.ingest import DEFAULT_INDEX, ROOT
from src.retrieve import Retriever

load_dotenv(ROOT / ".env")


@st.cache_resource
def load_retriever(index_version):
    return Retriever(DEFAULT_INDEX)


def show_results(hits, answer, generation_error=None):
    st.subheader("Answer")
    used_ids = set()
    if generation_error:
        st.warning(generation_error)
    elif answer.status == "answered":
        for claim in answer.claims:
            ids = list(dict.fromkeys(citation["source_id"] for citation in claim["citations"]))
            used_ids.update(ids)
            st.text(f'{claim["text"]} ' + " ".join(f"[{source_id}]" for source_id in ids))
            for citation in claim["citations"]:
                st.text(f'[{citation["source_id"]}] “{citation["quote"]}”')
    else:
        st.info(answer.message)

    st.subheader("Retrieved evidence")
    for hit in hits:
        cited = " · cited" if hit["id"] in used_ids else ""
        label = f'[{hit["id"]}] {hit["title"]} · similarity {hit["score"]:.2f}{cited}'
        with st.expander(label, expanded=hit["id"] in used_ids):
            st.text(f'Document: {hit["document"]}\nSource: {hit["source"]}\nChunk: {hit["chunk_id"]}')
            if hit["source_url"]:
                st.link_button("Open original source", hit["source_url"])
            st.text(hit["text"])


def main():
    st.set_page_config(page_title="NexusAI Research Assistant", page_icon="📚")
    st.title("NexusAI Research Assistant")
    st.caption("Ask a question about the Panama Papers corpus and inspect the supporting passages.")

    if not DEFAULT_INDEX.is_file():
        st.info("Build the search index from a terminal in the project folder.")
        st.code("python -m src.index", language="powershell")
        st.stop()

    with st.form("question_form"):
        question = st.text_input("Question", max_chars=1000).strip()
        top_k = st.slider("Number of passages to retrieve", 1, 10, 5)
        submit = st.form_submit_button("Ask", type="primary")
    if submit and not question:
        st.warning("Enter a question first.")
    if submit and question:
        st.session_state.pop("result", None)
        st.session_state.pop("result_question", None)
        try:
            with st.spinner("Finding relevant passages…"):
                retriever = load_retriever(DEFAULT_INDEX.stat().st_mtime_ns)
                hits = retriever.search(question, top_k)
        except (RuntimeError, ValueError, OSError, BadZipFile) as error:
            st.error(f"Could not search the index. Check the index and embedding model. {error}")
            st.stop()

        answer = None
        generation_error = None
        if not os.getenv("GEMINI_API_KEY"):
            generation_error = "Add GEMINI_API_KEY to .env to generate answers. Retrieved evidence is available below."
        else:
            try:
                with st.spinner("Checking the evidence and generating an answer…"):
                    answer = generate_answer(question, hits)
            except (APIError, HTTPError, ValueError):
                generation_error = (
                    "Gemini could not generate an answer. Check your API key, model, quota, and connection."
                )
        st.session_state["result"] = (hits, answer, generation_error)
        st.session_state["result_question"] = question

    if "result" in st.session_state:
        st.caption(f'Question: {st.session_state["result_question"]}')
        show_results(*st.session_state["result"])


if __name__ == "__main__":
    main()
