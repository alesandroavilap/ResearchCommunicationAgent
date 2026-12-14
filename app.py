import streamlit as st

from pypdf import PdfReader
from docx import Document

from agent import get_agent_response, validate_communication
from agent_tools import readability_score


# Configure the application
st.set_page_config(
    page_title="Northstar Advisory",
    page_icon="📄",
    layout="wide"
)


# Application styling
st.markdown("""
<style>
    .block-container {
        max-width: 1400px;
        padding-top: 2rem;
    }

    h1, h2, h3 {
        color: #5279A8;
    }
</style>
""", unsafe_allow_html=True)


# Application title
st.title("Northstar Advisory")
st.subheader("Research-to-Client Communication Agent")

st.write(
    "Transform approved technical research into clear, "
    "accurate and audience-specific communications."
)

st.divider()


# Read an uploaded research document
def read_document(uploaded_file):

    if uploaded_file.name.endswith(".txt"):
        return uploaded_file.getvalue().decode("utf-8")

    elif uploaded_file.name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)

        text = ""

        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"

        return text

    elif uploaded_file.name.endswith(".docx"):
        document = Document(uploaded_file)

        text = ""

        for paragraph in document.paragraphs:
            text += paragraph.text + "\n"

        return text

    return ""


# Sidebar communication settings
with st.sidebar:

    st.header("Communication Settings")

    audience = st.selectbox(
        "Target Audience",
        [
            "Client",
            "CFO",
            "Executive",
            "Board of Directors",
            "Technical Reviewer"
        ]
    )

    output_format = st.selectbox(
        "Communication Format",
        [
            "Executive Summary",
            "Professional Email",
            "Briefing Note",
            "Talking Points"
        ]
    )

    tone = st.selectbox(
        "Tone",
        [
            "Audience Default",
            "Professional",
            "Formal",
            "Conversational",
            "Direct"
        ]
    )

    detail_level = st.selectbox(
        "Detail Level",
        [
            "Audience Default",
            "Concise",
            "Standard",
            "Detailed"
        ]
    )

    st.divider()

    st.caption("Northstar Advisory | AI Communication Workspace")
    st.caption("All generated communications require human review.")


# Research inputs
st.header("1. Approved Research")

uploaded_file = st.file_uploader(
    "Upload a completed research memo",
    type=["txt", "pdf", "docx"]
)

research_memo = ""

if uploaded_file is not None:

    try:
        research_memo = read_document(uploaded_file)

        if research_memo.strip():
            st.success("Research memo loaded successfully.")
        else:
            st.warning("No readable text was found in the document.")

    except Exception as e:
        st.error(f"Unable to read document: {e}")


memo_id = st.selectbox(
    "Research Memo ID",
    [
        "Custom Research",
        "RM001",
        "RM002"
    ]
)


approved_conclusions = st.text_area(
    "Approved Conclusions",
    placeholder="Enter the approved conclusions from the research.",
    height=150
)

risks_caveats = st.text_area(
    "Key Risks, Caveats and Assumptions",
    placeholder="Enter all important conditions, risks and limitations.",
    height=150
)


# Generate the communication
if st.button(
    "Generate Communication",
    type="primary",
    use_container_width=True
):

    if not research_memo.strip():
        st.warning("Please upload a readable research memo.")

    elif not approved_conclusions.strip():
        st.warning("Please enter the approved conclusions.")

    elif not risks_caveats.strip():
        st.warning("Please enter the key risks and caveats.")

    else:

        # Remove previous results before generating a new draft
        st.session_state.pop("result", None)

        try:

            with st.spinner("Generating and validating communication..."):

                draft, sources = get_agent_response(
                    research_memo,
                    approved_conclusions,
                    risks_caveats,
                    audience,
                    output_format,
                    tone,
                    detail_level,
                    memo_id
                )

                validation = validate_communication(
                    research_memo,
                    approved_conclusions,
                    risks_caveats,
                    draft
                )

                readability = readability_score.invoke({
                    "draft": draft
                })

                # Save results in session state
                st.session_state["result"] = {
                    "research": research_memo,
                    "draft": draft,
                    "sources": sources,
                    "validation": validation,
                    "readability": readability,
                    "audience": audience,
                    "format": output_format
                }

        except Exception as e:
            st.error(f"An error occurred: {e}")


# Display the generated results
if "result" in st.session_state:

    result = st.session_state["result"]

    st.divider()
    st.header("2. Communication Review")

    st.caption(
        f"Audience: {result['audience']} | "
        f"Format: {result['format']}"
    )

    original_column, draft_column = st.columns(2)

    with original_column:

        st.subheader("Original Research")

        with st.container(height=450, border=True):
            st.text(result["research"])

    with draft_column:

        st.subheader("Generated Communication")

        with st.container(height=450, border=True):
            st.markdown(result["draft"])

    st.download_button(
        "Download Communication",
        data=result["draft"],
        file_name="client_communication.txt",
        mime="text/plain"
    )


    # Display readability measurements
    st.divider()
    st.header("3. Quality Assessment")

    grade_column, words_column = st.columns(2)

    grade_column.metric(
        "Reading Grade Level",
        result["readability"]["reading_grade"]
    )

    words_column.metric(
        "Word Count",
        result["readability"]["word_count"]
    )


    # Display conclusion and caveat validation
    st.subheader("Conclusion and Caveat Preservation")

    st.info("AI-generated assessment. Human verification is required.")

    st.markdown(result["validation"])


    # Display retrieved RAG documents
    with st.expander("Retrieved Knowledge Base Documents"):

        for source in result["sources"]:
            st.write(source)
