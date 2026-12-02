
import streamlit as st

from app import run_investigation


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Fake News Investigator",
    page_icon="🔎",
    layout="centered"
)

st.title("🔎 AI Fake News Investigator")

st.write(
    "Investigate factual claims, evaluate news sources, "
    "and analyze suspicious images using AI agents."
)


# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []


# ==========================================
# USER INPUT
# ==========================================

st.subheader("Investigation Request")

user_input = st.text_area(
    "What would you like to investigate?",
    placeholder=(
        "Example: Is this image showing a flood "
        "in Hyderabad genuine?"
    ),
    height=100
)


# ==========================================
# IMAGE UPLOAD
# ==========================================

st.subheader("Upload an Image (Optional)")

uploaded_image = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Maximum image size: 15 MB"
)

image_bytes = None
image_mime_type = None

if uploaded_image is not None:

    image_bytes = uploaded_image.getvalue()
    image_mime_type = uploaded_image.type

    st.image(
        image_bytes,
        caption="Uploaded Image",
        use_container_width=True
    )

    st.success("Image uploaded successfully!")


# ==========================================
# INVESTIGATION BUTTON
# ==========================================

if st.button("Investigate", type="primary"):

    if not user_input.strip() and uploaded_image is None:

        st.warning(
            "Enter an investigation request or upload an image."
        )

    else:

        if not user_input.strip():

            user_input = (
                "Analyze this uploaded image for visible "
                "inconsistencies, possible manipulation "
                "indicators, and misleading context."
            )

        try:

            with st.spinner(
                "AI agents are investigating..."
            ):

                result = run_investigation(
                    user_input=user_input,
                    image_bytes=image_bytes,
                    image_mime_type=image_mime_type
                )

            st.session_state.history.append({
                "question": user_input,
                "result": result
            })

            st.success("Investigation completed!")

        except Exception as error:

            st.error(f"Investigation failed: {error}")


# ==========================================
# DISPLAY CURRENT SESSION HISTORY
# ==========================================

st.divider()

st.subheader("Investigation History")

if not st.session_state.history:

    st.info("Your investigation reports will appear here.")

else:

    for index, item in enumerate(
        reversed(st.session_state.history),
        start=1
    ):

        with st.expander(
            f"Investigation {index}: {item['question'][:60]}"
        ):

            st.markdown(item["result"])


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "AI Fake News Investigator | "
    "LangChain + LangGraph + Groq"
)
