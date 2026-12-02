
import os
import streamlit as st
import fitz  # PyMuPDF
from docx import Document
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv(override=True)

# Page configuration
st.set_page_config(
    page_title="AI Resume Reviewer",
    page_icon="📄",
    layout="wide"
)

# Initialize Groq
api_key = os.getenv("GROQ_API_KEY")

st.title("📄 AI Resume Reviewer")
st.write(
    "Upload your resume and receive AI-powered feedback "
    "to improve your job application."
)

# Extract text from PDF
def extract_pdf(file):
    text = ""
    pdf = fitz.open(stream=file.getvalue(), filetype="pdf")

    try:
        for page in pdf:
            text += page.get_text() + "\n"
    finally:
        pdf.close()

    return text.strip()


# Extract text from DOCX
def extract_docx(file):
    document = Document(file)

    paragraphs = [
        paragraph.text
        for paragraph in document.paragraphs
    ]

    # Include text inside tables
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                paragraphs.append(cell.text)

    return "\n".join(paragraphs).strip()


# Upload section
uploaded_file = st.file_uploader(
    "Upload your resume",
    type=["pdf", "docx"]
)

job_description = st.text_area(
    "Paste the job description (optional)",
    placeholder="Paste the target job description here..."
)

if st.button("Analyze Resume", type="primary"):

    if not api_key:
        st.error(
            "GROQ_API_KEY is missing. Check your .env file."
        )

    elif not uploaded_file:
        st.warning("Please upload a PDF or DOCX resume.")

    else:
        try:
            # Extract resume text
            if uploaded_file.name.lower().endswith(".pdf"):
                resume_text = extract_pdf(uploaded_file)
            else:
                resume_text = extract_docx(uploaded_file)

            if not resume_text:
                st.error(
                    "No text was extracted. "
                    "The PDF may be scanned or image-based."
                )

            else:
                with st.expander("View extracted resume text"):
                    st.text(resume_text)

                prompt = f"""
                You are an experienced technical recruiter
                and resume reviewer.

                Review the resume using the information provided.

                RESUME:
                {resume_text[:18000]}

                JOB DESCRIPTION:
                {job_description[:8000] if job_description else
                 "No job description provided."}

                Provide the following sections in Markdown:

                1. Overall resume score out of 100.
                2. Short professional summary of the resume.
                3. Key strengths.
                4. Weaknesses and missing information.
                5. Technical skills identified.
                6. Missing or relevant skills for the target job.
                7. ATS compatibility and formatting improvements.
                8. Suggestions to improve project descriptions.
                9. Five specific recommended improvements.
                10. A final action plan.

                If a job description is provided, assess how well
                the resume matches it.

                Do not invent qualifications or experience.
                Explain that your score is an estimate, not an
                actual ATS score or hiring decision.
                """

                with st.spinner("AI is reviewing your resume..."):

                    client = Groq(api_key=api_key)

                    response = client.chat.completions.create(
                        model="openai/gpt-oss-20b",
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are a professional resume "
                                    "reviewer. Be specific, fair, "
                                    "constructive, and accurate."
                                )
                            },
                            {
                                "role": "user",
                                "content": prompt
                            }
                        ],
                        temperature=0.3,
                        max_tokens=2000
                    )

                    review = response.choices[0].message.content

                st.success("Resume analysis completed!")

                st.subheader("Your Resume Review")
                st.markdown(review)

                st.download_button(
                    label="Download Review",
                    data=review,
                    file_name="resume_review.md",
                    mime="text/markdown"
                )

        except Exception:
            st.error(
                "Analysis failed. Check your API key, model access, "
                "network connection, and uploaded document."
            )
            st.info(
                "For troubleshooting, inspect the terminal output. "
                "Do not share your API key."
            )
