# AI Resume Reviewer

An AI-powered resume reviewing application built with Python, Streamlit, and Groq LLM. It analyzes uploaded resumes and provides actionable feedback to improve resume quality and job application readiness.

## Problem Statement

Job seekers often struggle to identify weaknesses in their resumes and understand how well their skills align with a target job description.

This application uses an LLM to review resumes, identify improvement areas, and provide structured feedback.

## Features

- Upload resumes in PDF and DOCX formats.
- Extract text from uploaded documents.
- Optionally provide a target job description.
- Generate an overall resume score out of 100.
- Identify key strengths and weaknesses.
- Extract technical skills from the resume.
- Identify relevant and missing skills.
- Evaluate ATS compatibility and formatting.
- Suggest improvements to project descriptions.
- Generate a personalized improvement action plan.
- Download the generated review as a Markdown file.

## Tech Stack

- Python
- Streamlit
- Groq API
- PyMuPDF
- python-docx
- python-dotenv

## Project Structure

```text
Day 2/
├── app.py
├── requirements.txt
├── README.md
└── .env

