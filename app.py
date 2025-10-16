import streamlit as st
from modules.file_handler import (
    save_uploaded_file,
    extract_text_from_pdf,
    extract_text_from_txt,
    get_pdf_total_pages,
)
from modules.text_preprocessing import clean_text
from modules.summarization import summarize_text
from modules.question_generator import generate_questions_from_text
from modules.answer_generation import generate_answers_from_text
from modules.mcq_generation import generate_mcqs

# --- Page Config ---
st.set_page_config(page_title="AI Quiz & Q&A Generator", layout="wide")
st.title("📚 AI Quiz & Q&A Generator")

# --- Initialize Session State ---
for var in [
    "file_path",
    "extracted_text",
    "cleaned_text",
    "summary",
    "questions",
    "answers_list",
    "mcqs",
]:
    if var not in st.session_state:
        st.session_state[var] = None

# --- File Upload ---
uploaded_file = st.file_uploader("📤 Upload a PDF or TXT file", type=["pdf", "txt"])

if uploaded_file:
    # Save file
    if st.session_state["file_path"] is None:
        st.session_state["file_path"] = save_uploaded_file(uploaded_file)
        st.success(f"✅ File uploaded: {uploaded_file.name}")

    # --- PDF Handling ---
    if uploaded_file.type == "application/pdf":
        total_pages = get_pdf_total_pages(st.session_state["file_path"])
        pages_input = st.text_input(
            f"Enter pages (0-{total_pages-1}), separated by commas:", key="pages_input"
        )
        pages = [int(p.strip()) for p in pages_input.split(",") if p.strip().isdigit()] if pages_input else None

        if st.button("📄 Extract Text from PDF", key="extract_pdf"):
            st.session_state["extracted_text"] = extract_text_from_pdf(
                st.session_state["file_path"], pages
            )
            st.success("✅ Text extracted from PDF!")

    # --- TXT Handling ---
    elif uploaded_file.type == "text/plain":
        if st.button("📄 Extract Text from TXT", key="extract_txt"):
            st.session_state["extracted_text"] = extract_text_from_txt(st.session_state["file_path"])
            st.success("✅ Text extracted from TXT!")

# --- Continue only if text is extracted ---
if st.session_state["extracted_text"]:
    if st.session_state["cleaned_text"] is None:
        st.session_state["cleaned_text"] = clean_text(st.session_state["extracted_text"])

    # --- Tabs for Modules ---
    tab1, tab2, tab3 = st.tabs(["📝 Summary", "❓ Q&A", "📊 MCQs"])

    # --- Summary Tab ---
    with tab1:
        if st.session_state["summary"] is None:
            st.session_state["summary"] = summarize_text(
                st.session_state["cleaned_text"], max_length=150, min_length=40
            )
        st.subheader("📄 Document Summary")
        st.text_area("Summary", st.session_state["summary"], height=200)

    # --- Q&A Tab ---
    with tab2:
        if st.session_state["questions"] is None or st.session_state["answers_list"] is None:
            st.session_state["questions"] = generate_questions_from_text(
                st.session_state["cleaned_text"], max_questions=10
            )
            st.session_state["answers_list"] = generate_answers_from_text(
                st.session_state["questions"], st.session_state["cleaned_text"]
            )
        st.subheader("🔎 Generated Questions & Answers")
        for item in st.session_state["answers_list"]:
            st.write(f"**Q:** {item['question']}")
            st.write(f"**A:** {item['answer']}\n")

    # --- MCQs Tab ---
    with tab3:
        if st.session_state["mcqs"] is None:
            questions = generate_questions_from_text(st.session_state["cleaned_text"], max_questions=10)
            answers_list = generate_answers_from_text(questions, st.session_state["cleaned_text"])
            answers_text = [a['answer'] for a in answers_list]
            st.session_state["mcqs"] = generate_mcqs(questions, answers_text, max_mcqs=5)

        st.subheader("📝 Interactive MCQs")
        mcqs = st.session_state["mcqs"]

        # Initialize session_state for all MCQs
        for i, m in enumerate(mcqs, 1):
            if f"user_choice_{i}" not in st.session_state:
                st.session_state[f"user_choice_{i}"] = None
            if f"submitted_{i}" not in st.session_state:
                st.session_state[f"submitted_{i}"] = False

        for i, m in enumerate(mcqs, 1):
            st.write(f"**Q{i}: {m['question']}**")

            # Radio button with unique key
            user_choice = st.radio(
                f"Select your answer for Q{i}:",
                m["options"],
                key=f"user_choice_{i}"
            )

            # Submit button with unique key
            if st.button(f"Submit Answer for Q{i}", key=f"submit_{i}"):
                st.session_state[f"submitted_{i}"] = True

            # Feedback
            if st.session_state[f"submitted_{i}"]:
                if st.session_state[f"user_choice_{i}"] == m["answer"]:
                    st.success("🎉 Correct! Well done.")
                else:
                    st.error(f"❌ Wrong! Correct answer: {m['answer']}")

            st.markdown("---")
