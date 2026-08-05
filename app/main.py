"""Streamlit application entry point for StudyMate AI."""

from html import escape
import hashlib
from pathlib import Path
import re
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.document_processor import extract_pdf_pages
from src.llm_client import LLMServiceError, get_gemini_client
from src.rag_pipeline import answer_question
from src.study_tools import generate_quiz, generate_study_notes, generate_summary
from src.text_chunker import chunk_document_pages
from src.vector_store import (
    EMBEDDING_MODEL_NAME,
    clear_collection,
    index_chunks,
)


SHOW_DEVELOPER_DETAILS = False


# Configure the browser tab before rendering any other Streamlit element.
st.set_page_config(
    page_title="StudyMate AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Keep all visual rules together so the theme is easy for beginners to adjust.
CUSTOM_CSS = """
<style>
:root{--green:#6FAE95;--pale:#DCEFE7;--accent:#4F8F7C;--dark:#2F3A38;--grey:#667370;--light:#E7ECE9;--off:#F7FAF8;--white:#FFFFFF}
.stApp{background:var(--off);color:var(--dark)}
.block-container{max-width:1320px;padding-top:1.25rem;padding-bottom:1.75rem}
h1,h2,h3,p,label{color:var(--dark)}

/* Neutralize Streamlit's default top chrome so it blends into the workspace. */
[data-testid="stHeader"]{height:2.25rem;background:var(--off);box-shadow:none}
[data-testid="stToolbar"],#MainMenu,[data-testid="stDecoration"],[data-testid="stStatusWidget"]{display:none!important}
[data-testid="stHeader"] [data-testid="stHeaderActionElements"]{display:none!important}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#334843 0%,#3D5D54 100%);border:0}
[data-testid="stSidebar"] *{color:#fff}
[data-testid="stSidebar"] p{color:#DCE8E5!important}
.side-brand{display:flex;align-items:center;gap:.75rem;margin:.2rem 0 1.5rem}
.side-logo{display:grid;width:44px;height:44px;place-items:center;border:1px solid #ffffff2e;border-radius:13px;background:#4faf8f2e;font-size:1.35rem}
.side-name{font-size:1.12rem;font-weight:750}.side-tag{color:#AFC5C0;font-size:.73rem}
.status-card{margin-bottom:.65rem;padding:.8rem .9rem;border:1px solid #ffffff1a;border-radius:12px;background:#ffffff0f}
.status-label{color:#AFC5C0;font-size:.74rem}.status-value{margin-top:.2rem;color:#fff;font-size:.87rem;font-weight:650}
.dot{display:inline-block;width:8px;height:8px;margin-right:.45rem;border-radius:50%;background:#84918F}.dot.on{background:#63D3AD;box-shadow:0 0 0 3px #63d3ad1f}
[data-testid="stSidebar"] .stButton>button{border:1px solid #ffffff38;background:#ffffff14;color:#fff}
[data-testid="stSidebar"] .stButton>button:hover{border-color:var(--accent);background:#4faf8f33;color:#fff}
.hero{position:relative;overflow:hidden;margin-bottom:1.55rem;padding:2.6rem 2.7rem;border:1px solid #CEE4DA;border-radius:26px;background:linear-gradient(125deg,#DCEFE7 0%,#F3F8F5 68%,#E8F3EE 100%);box-shadow:0 12px 32px #2f3a380d}
.hero:before{content:"";position:absolute;left:54%;bottom:-115px;width:245px;height:245px;border-radius:50%;background:#ffffff5c}
.hero:after{content:"";position:absolute;right:-55px;top:-95px;width:260px;height:260px;border-radius:50%;background:#6fae9521}
.badge{position:relative;z-index:1;display:inline-block;margin-bottom:1rem;padding:.38rem .75rem;border:1px solid #4f8f7c2e;border-radius:99px;background:#ffffffad;color:var(--accent);font-size:.75rem;font-weight:720}
.hero h1{position:relative;z-index:1;margin:0;font-size:clamp(2.7rem,6vw,4rem);font-weight:780;letter-spacing:-.05em;line-height:1.02}
.hero p{position:relative;z-index:1;max-width:720px;margin:.75rem 0 0;color:var(--grey);font-size:1.08rem;line-height:1.55}
.hero .helper{margin-top:.45rem;color:var(--accent);font-size:.9rem;font-weight:650}
.metric-card{min-height:116px;padding:1.15rem 1.25rem;border:1px solid #DEE7E2;border-radius:18px;background:#fff;box-shadow:0 6px 18px #2f3a3809}
.metric-card.tint{background:#F4F9F6;border-color:#D8E9E1}
.metric-head{display:flex;align-items:center;justify-content:space-between;color:var(--grey);font-size:.81rem;font-weight:650}
.metric-icon{display:grid;width:38px;height:38px;place-items:center;border-radius:50%;background:var(--pale)}
.metric-value{margin-top:.5rem;color:var(--dark);font-size:1.8rem;font-weight:780}
.section-title{margin:1.6rem 0 .1rem;font-size:1.23rem;font-weight:730}.section-note{margin-bottom:.8rem;color:var(--grey);font-size:.87rem}
[data-testid="stFileUploader"]{padding:.75rem;border:1.5px dashed var(--green);border-radius:22px;background:#F3F9F6;transition:.2s}
[data-testid="stFileUploader"]:hover{background:var(--pale);box-shadow:0 7px 20px #2e7d6b12}
[data-testid="stFileUploaderDropzone"]{padding:1.3rem;border:0;background:transparent}
[data-testid="stFileUploader"] button{border-color:var(--green);background:var(--green);color:#fff}
.file-list{margin-top:.7rem;padding:.75rem .9rem;border:1px solid #DCE7E3;border-radius:12px;background:#fff;color:var(--grey);font-size:.84rem}
.file-pill{display:inline-block;margin:.3rem .3rem 0 0;padding:.3rem .55rem;border-radius:8px;background:var(--light);color:var(--dark)}
.stTabs [data-baseweb="tab-list"]{gap:.45rem;margin-top:1.4rem;padding:.35rem;border-radius:14px;background:var(--light)}
.stTabs [data-baseweb="tab"]{height:42px;padding:0 1rem;border-radius:10px;color:var(--grey);font-weight:650}
.stTabs [aria-selected="true"]{background:var(--green)!important;color:#fff!important}.stTabs [data-baseweb="tab-highlight"]{display:none}
.welcome,.empty,.citation{border:1px solid #DDE6E3;border-radius:16px;background:#fff;box-shadow:0 5px 16px #26323809}
.welcome{padding:1.35rem 1.45rem;border-left:4px solid var(--green);background:#EFF8F4}.welcome h3,.empty h3{margin:0 0 .35rem;font-size:1rem}.welcome p,.empty p,.citation p{margin:0;color:var(--grey);font-size:.88rem;line-height:1.6}
.chip-label{margin:1rem 0 .4rem;color:var(--grey);font-size:.75rem;font-weight:700}
.stButton>button{border:1px solid #D8E4E0;border-radius:10px;background:#fff;color:var(--dark)}.stButton>button:hover{border-color:var(--accent);color:var(--green)}
.stButton>button:disabled{border-color:#DDE5E2;background:#F3F6F5;color:#7B8788;opacity:1}
.citation{min-height:105px;padding:1rem 1.1rem;background:var(--light)}.citation b{display:block;margin-bottom:.35rem;color:var(--green);font-size:.72rem;letter-spacing:.04em}
.empty{margin:.75rem 0 1rem;padding:1.5rem;text-align:center}.empty-icon{display:grid;width:48px;height:48px;margin:0 auto .8rem;place-items:center;border-radius:14px;background:var(--pale);font-size:1.3rem}
.ai-message{padding:1rem 1.1rem;border-radius:15px;background:var(--pale);color:#263A35}.user-message{padding:1rem 1.1rem;border-radius:15px;background:var(--light);color:var(--dark)}
[data-testid="stChatMessage"]{border:1px solid #D8E6E0;border-radius:15px;background:var(--pale);color:#263A35}
[data-testid="stChatMessage"] p,[data-testid="stChatMessage"] li,[data-testid="stChatMessage"] strong,[data-testid="stChatMessage"] h1,[data-testid="stChatMessage"] h2,[data-testid="stChatMessage"] h3,[data-testid="stChatMessage"] h4{color:#263A35!important}
[data-testid="stChatMessage"] [data-testid="stCaptionContainer"] p{color:#5B6B66!important}
[data-testid="stExpander"] p,[data-testid="stExpander"] li,[data-testid="stExpander"] strong{color:#2F3A38}

/* Keep the disabled chat composer soft, readable, and consistent with the calm theme. */
[data-testid="stChatInput"]{padding:.2rem;background:transparent!important}
[data-testid="stChatInput"]>div,[data-testid="stChatInput"] [data-baseweb="textarea"],[data-testid="stChatInput"] [data-testid="stChatInputContainer"]{border:1px solid #CBDDD5!important;border-radius:16px!important;background:#EFF6F3!important;box-shadow:none!important}
[data-testid="stChatInput"] textarea,[data-testid="stChatInput"] textarea:disabled{background:transparent!important;color:var(--grey)!important;-webkit-text-fill-color:var(--grey)!important;opacity:1!important}
[data-testid="stChatInput"] button,[data-testid="stChatInput"] button:disabled{border:0!important;border-radius:10px!important;background:#A8C9BB!important;color:#FFFFFF!important;opacity:1!important}
.help-card{min-height:142px;padding:1.1rem;border:1px solid #DEE7E2;border-radius:16px;background:#fff;box-shadow:0 5px 15px #2f3a3808}
.help-icon{display:grid;width:36px;height:36px;margin-bottom:.75rem;place-items:center;border-radius:50%;background:var(--pale)}
.help-card h4{margin:0 0 .3rem;color:var(--dark);font-size:.9rem}.help-card p{margin:0;color:var(--grey);font-size:.78rem;line-height:1.45}
.st-key-feature_ask button,.st-key-feature_summary button,.st-key-feature_quiz button,.st-key-feature_notes button{min-height:88px;padding:.8rem;border:1px solid #D8E4DF;border-radius:16px;background:#FFFFFF;color:var(--dark);box-shadow:0 5px 14px #2f3a3808;white-space:pre-line;line-height:1.35}
.st-key-feature_ask button p,.st-key-feature_summary button p,.st-key-feature_quiz button p,.st-key-feature_notes button p{white-space:pre-line;line-height:1.45;text-align:center}
.st-key-feature_ask button:hover,.st-key-feature_summary button:hover,.st-key-feature_quiz button:hover,.st-key-feature_notes button:hover{border-color:var(--green);background:#EFF7F3;color:var(--accent);transform:translateY(-1px)}
.st-key-feature_ask button[kind="primary"],.st-key-feature_summary button[kind="primary"],.st-key-feature_quiz button[kind="primary"],.st-key-feature_notes button[kind="primary"]{border-color:var(--accent);background:var(--green);color:#FFFFFF;box-shadow:0 7px 18px #4f8f7c24}
.info-panel-card{margin-bottom:.75rem;padding:1rem;border:1px solid #DDE7E2;border-radius:15px;background:#FFFFFF;box-shadow:0 4px 12px #2f3a3807}
.info-panel-card h4{margin:0 0 .35rem;color:var(--dark);font-size:.9rem}.info-panel-card p,.info-panel-card li{margin:.15rem 0;color:var(--grey);font-size:.78rem;line-height:1.5}.info-panel-card ul{margin:.35rem 0 0;padding-left:1.1rem}
[data-testid="stSelectbox"] [data-baseweb="select"]>div{border-color:#CBDDD5!important;border-radius:12px!important;background:#F8FAF9!important;color:var(--dark)!important;box-shadow:none!important}
[data-testid="stSelectbox"] [data-baseweb="select"] *{color:var(--dark)!important}
.footer{margin-top:2rem;padding-top:1rem;border-top:1px solid #DDE6E3;color:var(--grey);font-size:.79rem;text-align:center}
@media(max-width:700px){.block-container{padding-top:.75rem}.hero{padding:1.5rem}.stTabs [data-baseweb="tab"]{padding:0 .5rem}}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def metric_card(label: str, value: str, icon: str, tinted: bool = False) -> None:
    """Render a reusable dashboard metric without adding backend behavior."""
    style = "metric-card tint" if tinted else "metric-card"
    st.markdown(
        f'<div class="{style}"><div class="metric-head"><span>{label}</span>'
        f'<span class="metric-icon">{icon}</span></div><div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def empty_state(icon: str, title: str, description: str) -> None:
    """Render a consistent placeholder card for a future feature."""
    st.markdown(
        f'<div class="empty"><div class="empty-icon">{icon}</div><h3>{title}</h3>'
        f'<p>{description}</p></div>',
        unsafe_allow_html=True,
    )


def uploaded_files_signature(uploaded_files: list) -> str:
    """Fingerprint a file set from sorted names, sizes, and content hashes."""
    file_identities = []
    for uploaded_file in uploaded_files:
        file_bytes = uploaded_file.getvalue()
        file_identities.append(
            (
                uploaded_file.name,
                len(file_bytes),
                hashlib.sha256(file_bytes).hexdigest(),
            )
        )

    signature = hashlib.sha256()
    for file_name, file_size, content_hash in sorted(file_identities):
        identity = f"{file_name}\x00{file_size}\x00{content_hash}\x00"
        signature.update(identity.encode("utf-8"))
    return signature.hexdigest()


def reset_generated_outputs() -> None:
    """Remove generated work that belongs to a previous document set."""
    st.session_state["chat_history"] = []
    st.session_state["chat_error"] = ""
    st.session_state["latest_summary"] = {}
    st.session_state["current_quiz"] = {}
    st.session_state["quiz_question_index"] = 0
    st.session_state["quiz_checked"] = False
    st.session_state["quiz_generation"] += 1
    st.session_state["quiz_answers"] = {}
    st.session_state["quiz_submitted"] = False
    st.session_state["quiz_score"] = None
    st.session_state["latest_study_notes"] = None
    st.session_state["study_notes_error"] = None
    st.session_state["retrieval_results"] = []

    for stale_key in ("search_results", "rag_result", "latest_answer"):
        st.session_state.pop(stale_key, None)
    for state_key in list(st.session_state):
        if state_key.startswith("quiz_answer_"):
            del st.session_state[state_key]


def clear_conversation_state() -> None:
    """Clear chat-only state without touching documents or study tools."""
    st.session_state["chat_history"] = []
    st.session_state["chat_error"] = ""
    st.session_state["retrieval_results"] = []
    st.session_state["previous_generated_answer"] = None
    st.session_state["last_question"] = ""

    # Remove legacy chat results and any explicitly keyed temporary chat widgets.
    for chat_key in (
        "messages",
        "search_results",
        "rag_result",
        "latest_answer",
        "temporary_chat_input",
        "chat_input_value",
        "chat_draft",
    ):
        st.session_state.pop(chat_key, None)

    for state_key in list(st.session_state):
        if state_key.startswith(("message_source_", "message_debug_", "chat_temp_")):
            del st.session_state[state_key]


def render_feature_navigation() -> str:
    """Render visible feature cards and return the active feature name."""
    features = [
        ("Ask Anything", "💬 Ask Anything\nChat with your documents", "feature_ask"),
        ("Quick Summary", "📝 Quick Summary\nUnderstand the main ideas", "feature_summary"),
        ("Practice Quiz", "🧠 Practice Quiz\nTest your knowledge", "feature_quiz"),
        ("Study Notes", "📚 Study Notes\nPrepare for revision", "feature_notes"),
    ]
    navigation_columns = st.columns(4)
    active_feature = st.session_state["selected_feature"]
    valid_features = {feature_name for feature_name, _, _ in features}
    if active_feature not in valid_features:
        active_feature = "Ask Anything"
        st.session_state["selected_feature"] = active_feature

    for column, (feature_name, label, key) in zip(navigation_columns, features):
        with column:
            if st.button(
                label,
                key=key,
                type="primary" if feature_name == active_feature else "secondary",
                use_container_width=True,
            ):
                st.session_state["selected_feature"] = feature_name
                st.rerun()

    return active_feature

def render_chat_information_panel() -> None:
    """Show compact guidance beside the conversational workspace."""
    st.markdown(
        """
        <div class="info-panel-card">
            <h4>👋 Welcome</h4>
            <p>Ask one question at a time and StudyMate will explain your uploaded material clearly.</p>
        </div>
        <div class="info-panel-card">
            <h4>🌿 Grounded answers</h4>
            <p>Answers are created from your uploaded documents. Verify important details using the cited pages.</p>
        </div>
        <div class="info-panel-card">
            <h4>✨ Tips</h4>
            <ul>
                <li>Ask specific questions</li>
                <li>Use Simple mode for quick understanding</li>
                <li>Open sources to verify answers</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def process_documents(uploaded_files: list) -> tuple[list[dict], list[dict]]:
    """Extract every selected PDF while keeping failures isolated by file."""
    all_pages: list[dict] = []
    reports: list[dict] = []

    for uploaded_file in uploaded_files:
        try:
            pages, processing_info = extract_pdf_pages(uploaded_file)
            all_pages.extend(pages)

            # Keeping a short preview in the report avoids showing full documents.
            preview = "\n\n".join(page["text"] for page in pages)[:1500]
            reports.append({**processing_info, "preview": preview})
        except Exception as error:
            # This extra guard ensures an unexpected file error cannot stop the batch.
            reports.append(
                {
                    "file_name": getattr(uploaded_file, "name", "Unknown PDF"),
                    "total_pdf_pages": 0,
                    "pages_with_text": 0,
                    "total_extracted_characters": 0,
                    "errors": [f"The file could not be processed: {error}"],
                    "preview": "",
                }
            )

    return all_pages, reports


def show_processing_results(reports: list[dict]) -> None:
    """Display batch totals and one compact result expander for each PDF."""
    if not reports:
        return

    total_pages = sum(report["total_pdf_pages"] for report in reports)
    readable_pages = sum(report["pages_with_text"] for report in reports)
    total_characters = sum(report["total_extracted_characters"] for report in reports)

    st.markdown("##### Processing summary")
    result_one, result_two, result_three, result_four = st.columns(4)
    result_one.metric("Uploaded documents", len(reports))
    result_two.metric("Total PDF pages", total_pages)
    result_three.metric("Readable pages", readable_pages)
    result_four.metric("Extracted characters", f"{total_characters:,}")

    for report in reports:
        with st.expander(f"📄 {report['file_name']}"):
            st.write(f"**Total pages:** {report['total_pdf_pages']}")
            st.write(f"**Readable pages:** {report['pages_with_text']}")
            st.write(f"**Character count:** {report['total_extracted_characters']:,}")

            if report["errors"]:
                for error_message in report["errors"]:
                    st.error(error_message)

            appears_scanned = (
                report["total_pdf_pages"] > 0
                and report["pages_with_text"] == 0
                and not report["errors"]
            )
            if appears_scanned:
                st.warning(
                    "This PDF may contain scanned images rather than selectable text. "
                    "OCR support will be added later."
                )

            with st.expander("Text preview"):
                if report["preview"]:
                    st.text(report["preview"])
                    if report["total_extracted_characters"] > 1500:
                        st.caption("Preview limited to the first 1,500 characters.")
                else:
                    st.caption("No readable text is available to preview.")


def show_knowledge_base_summary() -> None:
    """Display the current chunking and indexing status."""
    report = st.session_state["indexing_report"]
    chunks = st.session_state["document_chunks"]
    knowledge_ready = bool(report) and bool(chunks) and not report["errors"]

    st.markdown("##### Knowledge base")
    knowledge_one, knowledge_two, knowledge_three, knowledge_four = st.columns(4)
    knowledge_one.metric("Extracted pages", len(st.session_state["document_pages"]))
    knowledge_two.metric("Chunks created", len(chunks))
    knowledge_three.metric("Chunks stored", report.get("stored_chunks", 0) if report else 0)
    knowledge_four.metric("Status", "Ready" if knowledge_ready else "Not built")
    st.caption(f"Embedding model: `{EMBEDDING_MODEL_NAME}`")

    if report and report["errors"]:
        for error_message in report["errors"]:
            st.error(error_message)


def result_sources_match_active_set(result: dict) -> bool:
    """Reject generated results whose sources do not match active documents."""
    active_document_set_id = st.session_state.get("active_document_set_id")
    if not active_document_set_id or not isinstance(result, dict):
        return False

    sources = result.get("sources", [])
    if not isinstance(sources, list):
        return False
    return all(
        isinstance(source, dict)
        and source.get("document_set_id") == active_document_set_id
        for source in sources
    )


def retrieved_document_set_ids() -> list[str]:
    """Collect document-set IDs currently attached to generated source records."""
    results: list[dict] = []
    results.extend(
        message
        for message in st.session_state.get("chat_history", [])
        if message.get("role") == "assistant"
    )
    for state_key in ("latest_summary", "current_quiz", "latest_study_notes"):
        result = st.session_state.get(state_key)
        if isinstance(result, dict) and result:
            results.append(result)

    document_set_ids = {
        str(source.get("document_set_id"))
        for result in results
        for source in result.get("sources", [])
        if isinstance(source, dict) and source.get("document_set_id")
    }
    return sorted(document_set_ids)


def show_assistant_message(message: dict) -> None:
    """Render one saved assistant answer with citations and optional debug data."""
    if not result_sources_match_active_set(message):
        st.error(
            "Internal data consistency error: this answer does not belong to "
            "the active document set."
        )
        return

    st.markdown(message["content"])
    st.caption(f"{message['answer_style']} · {message['model']}")

    sources = message.get("sources", [])
    if sources:
        with st.expander("View supporting sources"):
            for source in sources:
                with st.container(border=True):
                    st.markdown(
                        f"**[{source['citation_number']}] {source['source']} · "
                        f"Page {source['page_number']}**"
                    )
                    st.caption(f"Distance: {source['distance']:.4f}")
                    source_text = source["text"]
                    preview = source_text[:450] + ("…" if len(source_text) > 450 else "")
                    st.write(preview)

    if SHOW_DEVELOPER_DETAILS:
        with st.expander("Developer retrieval details"):
            if not sources:
                st.caption("No retrieval details are available for this answer.")
            for source in sources:
                st.markdown(
                    f"**Citation {source['citation_number']} · {source['source']} · "
                    f"Page {source['page_number']} · Distance {source['distance']:.6f}**"
                )
                st.code(source["text"], language=None)


def is_failed_rag_result(result: dict) -> bool:
    """Recognize backend failures that should not become assistant messages."""
    answer = str(result.get("answer", ""))
    failure_prefixes = (
        "Gemini could not answer the question:",
        "The document search could not be completed:",
        "The question could not be answered safely:",
        "Internal data consistency error:",
        "No active document set is available.",
    )
    return not answer or answer.startswith(failure_prefixes)


def get_valid_quiz_questions(quiz: dict) -> list[dict]:
    """Return only quiz records that are safe for the interface to render."""
    if not isinstance(quiz, dict):
        return []
    questions = quiz.get("questions", [])
    if not isinstance(questions, list):
        return []

    valid_questions = []
    supported_types = {"multiple_choice", "true_or_false", "short_answer"}
    for question in questions:
        if not isinstance(question, dict):
            continue
        if question.get("type") not in supported_types:
            continue
        if not str(question.get("question", "")).strip():
            continue
        if not str(question.get("correct_answer", "")).strip():
            continue
        if question["type"] == "multiple_choice":
            options = question.get("options", [])
            if not isinstance(options, list) or len(options) != 4:
                continue
            if any(
                not isinstance(option, dict)
                or option.get("label") not in {"A", "B", "C", "D"}
                or not str(option.get("text", "")).strip()
                for option in options
            ):
                continue
            if question.get("correct_option") not in {"A", "B", "C", "D"}:
                continue
        if question["type"] == "true_or_false" and question.get(
            "correct_option"
        ) not in {"True", "False"}:
            continue
        valid_questions.append(question)

    return valid_questions


def quiz_answer_is_correct(student_answer: str, question: dict) -> bool:
    """Compare a student response with generated answer data locally."""
    def normalize(value: object) -> str:
        normalized = " ".join(str(value).strip().casefold().split())
        return re.sub(r"[^\w\s]", "", normalized)

    if not normalize(student_answer):
        return False

    if question.get("type") in {"multiple_choice", "true_or_false"}:
        expected_value = question.get("correct_option", "")
    else:
        expected_value = question.get("correct_answer", "")

    return normalize(student_answer) == normalize(expected_value)


def format_student_quiz_answer(student_answer: str, question: dict) -> str:
    """Turn a stored option label into friendly review text."""
    if not student_answer:
        return "No answer provided"
    if question.get("type") == "multiple_choice":
        for option in question.get("options", []):
            if option.get("label") == student_answer:
                return f"{student_answer}. {option.get('text', '')}"
    return student_answer


# Central defaults keep every workflow safe across Streamlit reruns.
SESSION_DEFAULTS = {
    "processed_upload_signature": None,
    "active_document_set_id": None,
    "active_document_files": [],
    "document_pages": [],
    "document_chunks": [],
    "processing_reports": [],
    "processing_attempt_reports": [],
    "processing_notice": {},
    "indexing_report": {},
    "chat_history": [],
    "chat_error": "",
    "previous_generated_answer": None,
    "last_question": "",
    "latest_summary": {},
    "current_quiz": {},
    "quiz_answers": {},
    "quiz_submitted": False,
    "quiz_score": None,
    "quiz_question_index": 0,
    "quiz_checked": False,
    "quiz_generation": 0,
    "latest_study_notes": None,
    "study_notes_error": None,
    "retrieval_results": [],
    "selected_feature": "Ask Anything",
    "reset_clear_confirmation": False,
}

for state_key, default_value in SESSION_DEFAULTS.items():
    if state_key not in st.session_state:
        # Copy mutable defaults so each state entry owns its list or dictionary.
        st.session_state[state_key] = (
            default_value.copy()
            if isinstance(default_value, (dict, list))
            else default_value
        )

processed_document_count = sum(
    1
    for report in st.session_state["processing_reports"]
    if report["pages_with_text"] > 0
)
material_status = (
    f"{processed_document_count} document(s) processed"
    if st.session_state["processing_reports"]
    else "Ready for your PDFs"
)
material_dot_class = "dot on" if processed_document_count else "dot"
indexing_report = st.session_state["indexing_report"]
indexed_chunk_count = indexing_report.get("stored_chunks", 0) if indexing_report else 0
knowledge_is_ready = (
    bool(st.session_state["active_document_set_id"])
    and
    bool(st.session_state["document_chunks"])
    and bool(indexing_report)
    and not indexing_report["errors"]
)
knowledge_status = "Ready" if knowledge_is_ready else "Not initialized"
knowledge_dot_class = "dot on" if knowledge_is_ready else "dot"
questions_asked = sum(
    1 for message in st.session_state["chat_history"] if message.get("role") == "user"
)

# Creating the client checks local Gemini configuration without sending a request.
gemini_status_client = None
try:
    gemini_status_client = get_gemini_client()
    gemini_is_available = True
except (LLMServiceError, Exception):
    gemini_is_available = False
finally:
    if gemini_status_client is not None:
        try:
            close_status_client = getattr(gemini_status_client, "close", None)
            if callable(close_status_client):
                close_status_client()
        except Exception:
            pass
gemini_status = "Ready" if gemini_is_available else "Unavailable"
gemini_dot_class = "dot on" if gemini_is_available else "dot"


# The sidebar gives users a polished overview of future system connections.
with st.sidebar:
    st.markdown(
        '<div class="side-brand"><div class="side-logo">🎓</div><div>'
        '<div class="side-name">StudyMate AI</div>'
        '<div class="side-tag">A calmer learning workspace</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("#### Your study space")
    st.markdown(
        '<div class="status-card"><div class="status-label">AI Assistant</div>'
        f'<div class="status-value"><span class="{gemini_dot_class}"></span>'
        f'{gemini_status}</div></div>'
        '<div class="status-card"><div class="status-label">Knowledge Space</div>'
        f'<div class="status-value"><span class="{knowledge_dot_class}"></span>'
        f'{knowledge_status} · {indexed_chunk_count} chunks</div></div>'
        '<div class="status-card"><div class="status-label">Study Material</div>'
        f'<div class="status-value"><span class="{material_dot_class}"></span>'
        f'{material_status}</div></div>',
        unsafe_allow_html=True,
    )
    st.write("")
    if st.button("↻  Clear conversation", use_container_width=True):
        clear_conversation_state()
        st.toast("Conversation cleared")
        st.rerun()
    st.markdown(
        '<div class="side-tag" style="margin-top:1.2rem;text-align:center">'
        'Built for calm and focused learning.</div>',
        unsafe_allow_html=True,
    )


# The hero uses the requested soft-green treatment and concise product message.
st.markdown(
    '<header class="hero"><span class="badge">● &nbsp; AI-Powered RAG Study Assistant</span>'
    '<h1>StudyMate AI</h1>'
    '<p>Your calm AI study partner for notes, summaries, quizzes, and document understanding.</p>'
    '<p class="helper">Upload your study material and learn with less stress.</p></header>',
    unsafe_allow_html=True,
)


# These metrics are interface placeholders until backend features are connected.
metric_one, metric_two, metric_three = st.columns(3)
with metric_one:
    metric_card("Documents uploaded", str(processed_document_count), "📄", True)
with metric_two:
    metric_card("Questions asked", str(questions_asked), "💬")
with metric_three:
    metric_card("Study tools available", "4", "✦", True)


# Uploaded PDFs are processed and indexed together after explicit confirmation.
st.markdown('<div class="section-title">Start by uploading your study PDFs</div>', unsafe_allow_html=True)
st.markdown('<div class="section-note">Lecture notes, slides, chapters, or reading material</div>', unsafe_allow_html=True)
uploaded_files = st.file_uploader(
    "Drop PDF files here or browse from your device",
    type=["pdf"],
    accept_multiple_files=True,
    help="Select one or more PDFs, then process them into your knowledge space.",
    label_visibility="collapsed",
)
if uploaded_files:
    file_names = "".join(
        f'<span class="file-pill">📄 {escape(uploaded_file.name)}</span>'
        for uploaded_file in uploaded_files
    )
    st.markdown(f'<div class="file-list"><b>Selected files</b><br>{file_names}</div>', unsafe_allow_html=True)

    current_upload_signature = uploaded_files_signature(uploaded_files)
    active_document_set_id = st.session_state["active_document_set_id"]
    if active_document_set_id and current_upload_signature != active_document_set_id:
        st.warning(
            "Processing these files will replace the current study material and "
            "clear answers, summaries, quizzes, and notes created from earlier documents."
        )

    if st.button("Process documents", type="primary"):
        already_ready = (
            current_upload_signature == st.session_state["active_document_set_id"]
            and knowledge_is_ready
        )
        if already_ready:
            st.toast("These documents are already ready to study.")
        else:
            with st.status("Reading PDF documents...", expanded=True) as status:
                new_document_pages, new_processing_reports = process_documents(
                    uploaded_files
                )

                if not new_document_pages:
                    st.session_state["processing_attempt_reports"] = (
                        new_processing_reports
                    )
                    error_message = (
                        "No readable PDF text was found, so the knowledge space "
                        "was not replaced. Your previous study material is still active."
                    )
                    st.session_state["processing_notice"] = {
                        "type": "error",
                        "message": error_message,
                    }
                    status.update(label=error_message, state="error")
                else:
                    new_document_chunks = []
                    try:
                        status.update(label="Preparing searchable study sections...")
                        new_document_chunks = chunk_document_pages(new_document_pages)
                    except Exception as error:
                        new_document_chunks = []
                        chunking_error = str(error)

                    if not new_document_chunks:
                        st.session_state["processing_attempt_reports"] = (
                            new_processing_reports
                        )
                        error_message = (
                            "The PDFs were read, but no valid searchable sections "
                            "could be prepared. Your previous study material is still active."
                        )
                        if "chunking_error" in locals():
                            error_message = f"{error_message} ({chunking_error})"
                        st.session_state["processing_notice"] = {
                            "type": "error",
                            "message": error_message,
                        }
                        status.update(label=error_message, state="error")
                    else:
                        status.update(label="Building your knowledge space...")
                        clear_report = clear_collection(current_upload_signature)

                        if not clear_report["cleared"]:
                            st.session_state["processing_attempt_reports"] = (
                                new_processing_reports
                            )
                            if clear_report.get("removed_existing_collection"):
                                reset_generated_outputs()
                                st.session_state["document_pages"] = []
                                st.session_state["document_chunks"] = []
                                st.session_state["processing_reports"] = []
                                st.session_state["indexing_report"] = {}
                                st.session_state["active_document_set_id"] = None
                                st.session_state["active_document_files"] = []
                            error_message = (
                                clear_report["error"]
                                or "The previous knowledge space could not be replaced."
                            )
                            st.session_state["processing_notice"] = {
                                "type": "error",
                                "message": error_message,
                            }
                            status.update(label=error_message, state="error")
                        else:
                            # The old collection is gone. Index through a fresh
                            # collection lookup using only the replacement chunks.
                            new_indexing_report = index_chunks(
                                new_document_chunks,
                                document_set_id=current_upload_signature,
                            )
                            new_indexing_report["stored_chunks"] = (
                                new_indexing_report["indexed"]
                                + new_indexing_report["skipped_duplicates"]
                            )

                            if (
                                new_indexing_report["errors"]
                                or new_indexing_report["stored_chunks"] == 0
                            ):
                                # Clearing succeeded, so old generated outputs are
                                # no longer safe even though replacement indexing failed.
                                reset_generated_outputs()
                                st.session_state["document_pages"] = new_document_pages
                                st.session_state["document_chunks"] = new_document_chunks
                                st.session_state["processing_reports"] = (
                                    new_processing_reports
                                )
                                st.session_state["indexing_report"] = new_indexing_report
                                st.session_state["active_document_set_id"] = None
                                st.session_state["active_document_files"] = []
                                error_message = (
                                    "The PDFs were prepared, but replacement indexing "
                                    "failed. No knowledge space is currently active."
                                )
                                st.session_state["processing_notice"] = {
                                    "type": "error",
                                    "message": error_message,
                                }
                                status.update(label=error_message, state="error")
                            else:
                                reset_generated_outputs()
                                st.session_state["document_pages"] = new_document_pages
                                st.session_state["document_chunks"] = new_document_chunks
                                st.session_state["processing_reports"] = (
                                    new_processing_reports
                                )
                                st.session_state["indexing_report"] = new_indexing_report
                                st.session_state["active_document_set_id"] = (
                                    current_upload_signature
                                )
                                st.session_state["processed_upload_signature"] = (
                                    current_upload_signature
                                )
                                st.session_state["active_document_files"] = [
                                    uploaded_file.name for uploaded_file in uploaded_files
                                ]
                                st.session_state["processing_attempt_reports"] = []
                                st.session_state["processing_notice"] = {
                                    "type": "success",
                                    "message": (
                                        "Your knowledge space now contains only the "
                                        "currently processed documents."
                                    ),
                                }
                                status.update(
                                    label="Study material is ready",
                                    state="complete",
                                    expanded=False,
                                )
            st.rerun()
else:
    st.caption("PDF only · Multiple files supported · Documents are not processed yet")

show_processing_results(st.session_state["processing_reports"])

# Processing and indexing now happen together; show their saved outcome after reruns.
processing_notice = st.session_state["processing_notice"]
if processing_notice.get("type") == "success":
    st.success(processing_notice["message"])
elif processing_notice.get("type") == "error":
    st.error(processing_notice["message"])

if st.session_state.pop("reset_clear_confirmation", False):
    st.session_state["confirm_clear_knowledge_base"] = False
clear_spacer, clear_column = st.columns([3, 1])
with clear_column:
    with st.expander("Clear knowledge base"):
        confirm_clear = st.checkbox(
            "I understand this removes indexed passages.",
            key="confirm_clear_knowledge_base",
        )
        if st.button(
            "Confirm clear",
            disabled=not confirm_clear,
            use_container_width=True,
        ):
            with st.spinner("Clearing the knowledge base..."):
                clear_report = clear_collection()
            if clear_report["cleared"]:
                reset_generated_outputs()
                st.session_state["document_pages"] = []
                st.session_state["document_chunks"] = []
                st.session_state["processing_reports"] = []
                st.session_state["indexing_report"] = {}
                st.session_state["active_document_set_id"] = None
                st.session_state["processed_upload_signature"] = None
                st.session_state["active_document_files"] = []
                st.session_state["processing_notice"] = {}
                st.session_state["reset_clear_confirmation"] = True
                st.rerun()
            else:
                if clear_report.get("removed_existing_collection"):
                    reset_generated_outputs()
                    st.session_state["document_pages"] = []
                    st.session_state["document_chunks"] = []
                    st.session_state["processing_reports"] = []
                    st.session_state["indexing_report"] = {}
                    st.session_state["active_document_set_id"] = None
                    st.session_state["active_document_files"] = []
                st.error(clear_report["error"] or "The knowledge base could not be cleared.")

show_knowledge_base_summary()

if SHOW_DEVELOPER_DETAILS:
    with st.expander("Developer document-set details", expanded=False):
        active_debug_id = st.session_state["active_document_set_id"]
        active_debug_files = st.session_state["active_document_files"]
        st.code(active_debug_id or "No active document set", language=None)
        st.write(
            "**Active documents:** "
            + (", ".join(active_debug_files) if active_debug_files else "None")
        )
        st.write(f"**Indexed chunks:** {indexed_chunk_count}")
        source_document_set_ids = retrieved_document_set_ids()
        st.write(
            "**Document-set IDs found in retrieved sources:** "
            + (
                ", ".join(source_document_set_ids)
                if source_document_set_ids
                else "None"
            )
        )


# Visible card-style controls replace the understated default Streamlit tabs.
selected_feature = render_feature_navigation()

if selected_feature == "Ask Anything":
    chat_main_column, chat_info_column = st.columns([3, 1], gap="large")

    with chat_info_column:
        render_chat_information_panel()

    with chat_main_column:
        style_column, style_spacer = st.columns([1, 2])
        with style_column:
            st.caption("Choose how StudyMate should explain the answer.")
            answer_style = st.selectbox(
                "Answer style",
                ["Simple", "Detailed", "Exam Notes"],
                index=0,
                key="answer_style_selector",
            )

        # Redraw the stored conversation before accepting the next question.
        for message in st.session_state["chat_history"]:
            with st.chat_message(message["role"]):
                if message["role"] == "user":
                    st.markdown(message["content"])
                else:
                    show_assistant_message(message)

        if st.session_state["chat_error"]:
            st.error(st.session_state["chat_error"])

        chat_is_available = knowledge_is_ready and gemini_is_available
        question = st.chat_input(
            "Ask a question about your study material...",
            disabled=not chat_is_available,
        )

        if not knowledge_is_ready:
            st.caption("Process your PDFs to prepare the document chat.")
        elif not gemini_is_available:
            st.caption("Add a valid Gemini API key to enable document chat.")

        if question:
            # Capture history before adding the current message so the question
            # is not included twice in the prompt sent to the RAG pipeline.
            earlier_history = [
                {"role": message["role"], "content": message["content"]}
                for message in st.session_state["chat_history"]
            ]
            user_message = {"role": "user", "content": question}
            st.session_state["chat_history"].append(user_message)
            st.session_state["chat_error"] = ""

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Studying your documents..."):
                    try:
                        result = answer_question(
                            question,
                            conversation_history=earlier_history,
                            answer_style=answer_style,
                            active_document_set_id=st.session_state[
                                "active_document_set_id"
                            ],
                        )
                    except Exception:
                        result = {}

                if is_failed_rag_result(result):
                    st.session_state["chat_error"] = (
                        "StudyMate could not complete that answer. Please check your "
                        "connection and try the question again."
                    )
                    st.error(st.session_state["chat_error"])
                elif not result_sources_match_active_set(result):
                    st.session_state["chat_error"] = (
                        "Internal data consistency error: retrieved sources do not "
                        "belong to the active document set."
                    )
                    st.error(st.session_state["chat_error"])
                else:
                    assistant_message = {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result.get("sources", []),
                        "model": result.get("model", "Gemini"),
                        "answer_style": result.get("answer_style", answer_style),
                        "document_set_id": st.session_state[
                            "active_document_set_id"
                        ],
                    }
                    st.session_state["chat_history"].append(assistant_message)
                    show_assistant_message(assistant_message)

            # Refresh so the question metric and full chat use saved state.
            st.rerun()


if selected_feature == "Quick Summary":
    st.subheader("Make the reading feel lighter")
    st.caption("Turn long material into a clear overview you can review at your own pace.")
    summary_topic = st.text_input(
        "Topic (optional)",
        placeholder="Leave blank to summarize the documents broadly",
        key="summary_topic",
    )
    summary_control, summary_action = st.columns([2, 1])
    with summary_control:
        detail_level = st.selectbox(
            "Detail level",
            ["Short", "Standard", "Detailed"],
            index=1,
            key="summary_detail_level",
        )
    with summary_action:
        st.write("")
        generate_summary_clicked = st.button(
            "Generate Summary",
            disabled=not knowledge_is_ready,
            type="primary",
            use_container_width=True,
        )

    if not knowledge_is_ready:
        st.caption("Process your PDFs before creating a summary.")

    if generate_summary_clicked:
        with st.spinner("Creating your summary..."):
            try:
                st.session_state["latest_summary"] = generate_summary(
                    topic=summary_topic,
                    detail_level=detail_level,
                    document_set_id=st.session_state["active_document_set_id"],
                )
            except Exception:
                st.session_state["latest_summary"] = {
                    "content": "",
                    "sources": [],
                    "model": "",
                    "settings": {
                        "topic": summary_topic,
                        "detail_level": detail_level,
                    },
                    "error": "StudyMate could not create the summary. Please try again.",
                }

    latest_summary = st.session_state["latest_summary"]
    if latest_summary and not result_sources_match_active_set(latest_summary):
        st.error(
            "Internal data consistency error: this summary does not belong to "
            "the active document set."
        )
        latest_summary = {}
    if latest_summary:
        if latest_summary.get("error"):
            st.error(latest_summary["error"])

        summary_content = str(latest_summary.get("content", "")).strip()
        if summary_content:
            saved_summary_topic = str(
                latest_summary.get("settings", {}).get("topic", "")
            ).strip()
            summary_title = saved_summary_topic or "Document Summary"
            with st.container(border=True):
                # The interface owns the title so Gemini cannot replace the topic.
                st.subheader(summary_title)
                st.divider()
                # Markdown keeps Gemini's headings and bullet points readable.
                st.markdown(summary_content)
            st.caption(f"Generated with {latest_summary.get('model', 'Gemini')}")

            with st.expander("View supporting sources"):
                summary_sources = latest_summary.get("sources", [])
                if not summary_sources:
                    st.caption("No supporting sources were returned.")
                for source in summary_sources:
                    with st.container(border=True):
                        st.markdown(
                            f"**[{source['citation_number']}] {source['source']} · "
                            f"Page {source['page_number']}**"
                        )
                        source_text = source["text"]
                        source_preview = source_text[:450] + (
                            "…" if len(source_text) > 450 else ""
                        )
                        st.write(source_preview)

            st.download_button(
                "Download Summary",
                data=f"# {summary_title}\n\n{summary_content}",
                file_name="studymate-summary.md",
                mime="text/markdown",
                use_container_width=True,
            )
        elif not latest_summary.get("error"):
            st.warning("No summary content was returned. Please try again.")
    else:
        empty_state(
            "📝",
            "A simpler overview will appear here",
            "When you are ready, choose a document and StudyMate will organize the key ideas for you.",
        )


if selected_feature == "Practice Quiz":
    st.subheader("Practice without the pressure")
    st.caption("Use gentle practice questions to check your understanding and build confidence.")
    quiz_topic = st.text_input(
        "Topic (optional)",
        placeholder="Leave blank to use the documents broadly",
        disabled=not knowledge_is_ready,
        key="quiz_topic",
    )
    quiz_control_one, quiz_control_two, quiz_control_three = st.columns(3)
    with quiz_control_one:
        question_count = st.slider(
            "Number of questions",
            min_value=3,
            max_value=10,
            value=5,
            disabled=not knowledge_is_ready,
            key="quiz_question_count",
        )
    with quiz_control_two:
        quiz_difficulty = st.selectbox(
            "Difficulty",
            ["Easy", "Medium", "Hard"],
            index=1,
            disabled=not knowledge_is_ready,
            key="quiz_difficulty",
        )
    with quiz_control_three:
        quiz_type = st.selectbox(
            "Question type",
            ["Multiple Choice", "True or False", "Short Answer", "Mixed"],
            disabled=not knowledge_is_ready,
            key="quiz_type",
        )

    generate_column, regenerate_column = st.columns(2)
    with generate_column:
        generate_quiz_clicked = st.button(
            "Generate Quiz",
            disabled=not knowledge_is_ready,
            type="primary",
            use_container_width=True,
        )
    with regenerate_column:
        regenerate_quiz_clicked = st.button(
            "Regenerate Quiz",
            disabled=not knowledge_is_ready or not st.session_state["current_quiz"],
            use_container_width=True,
        )

    if not knowledge_is_ready:
        st.caption("Process your PDFs before generating a quiz.")

    if generate_quiz_clicked or regenerate_quiz_clicked:
        with st.spinner("Creating your practice quiz..."):
            try:
                quiz_result = generate_quiz(
                    topic=quiz_topic,
                    question_count=question_count,
                    difficulty=quiz_difficulty,
                    question_type=quiz_type,
                    document_set_id=st.session_state["active_document_set_id"],
                )
            except Exception:
                quiz_result = {
                    "questions": [],
                    "sources": [],
                    "model": "",
                    "settings": {},
                    "error": "StudyMate could not generate the quiz. Please try again.",
                }

        st.session_state["current_quiz"] = quiz_result
        st.session_state["quiz_question_index"] = 0
        st.session_state["quiz_checked"] = False
        st.session_state["quiz_generation"] += 1
        st.rerun()

    current_quiz = st.session_state["current_quiz"]
    if not isinstance(current_quiz, dict):
        current_quiz = {
            "questions": [],
            "sources": [],
            "error": "The quiz data was malformed. Please generate a new quiz.",
        }
        st.session_state["current_quiz"] = current_quiz
    if current_quiz and not result_sources_match_active_set(current_quiz):
        st.error(
            "Internal data consistency error: this quiz does not belong to "
            "the active document set."
        )
        current_quiz = {}
    quiz_questions = get_valid_quiz_questions(current_quiz)

    if current_quiz.get("error"):
        st.error(current_quiz["error"])

    if quiz_questions:
        saved_quiz_topic = str(
            current_quiz.get("settings", {}).get("topic", "")
        ).strip()
        quiz_title = saved_quiz_topic or "Practice Quiz"
        st.subheader(quiz_title)

        current_index = min(
            st.session_state["quiz_question_index"],
            len(quiz_questions) - 1,
        )
        st.session_state["quiz_question_index"] = current_index
        current_question = quiz_questions[current_index]
        answer_key = f"quiz_answer_{st.session_state['quiz_generation']}_{current_index}"

        st.caption(f"Question {current_index + 1} of {len(quiz_questions)}")
        with st.container(border=True):
            st.markdown(f"### {current_question['question']}")

            if current_question["type"] == "multiple_choice":
                option_lookup = {
                    option["label"]: option["text"]
                    for option in current_question["options"]
                }
                st.radio(
                    "Choose one answer",
                    list(option_lookup),
                    index=None,
                    format_func=lambda label: f"{label}. {option_lookup[label]}",
                    key=answer_key,
                    disabled=st.session_state["quiz_checked"],
                )
            elif current_question["type"] == "true_or_false":
                st.radio(
                    "Choose True or False",
                    ["True", "False"],
                    index=None,
                    key=answer_key,
                    disabled=st.session_state["quiz_checked"],
                )
            else:
                st.text_input(
                    "Your answer",
                    placeholder="Write a short answer",
                    key=answer_key,
                    disabled=st.session_state["quiz_checked"],
                )

        previous_column, next_column = st.columns(2)
        with previous_column:
            if st.button(
                "← Previous",
                disabled=current_index == 0,
                use_container_width=True,
            ):
                st.session_state["quiz_question_index"] = current_index - 1
                st.rerun()
        with next_column:
            is_final_question = current_index == len(quiz_questions) - 1
            if is_final_question:
                if st.button(
                    "Submit Quiz",
                    disabled=st.session_state["quiz_checked"],
                    type="primary",
                    use_container_width=True,
                ):
                    st.session_state["quiz_checked"] = True
                    st.rerun()
            elif st.button("Next →", use_container_width=True):
                st.session_state["quiz_question_index"] = current_index + 1
                st.rerun()

        if st.session_state["quiz_checked"]:
            score = 0
            for question_index, question_record in enumerate(quiz_questions):
                stored_answer_key = (
                    f"quiz_answer_{st.session_state['quiz_generation']}_{question_index}"
                )
                stored_answer = str(st.session_state.get(stored_answer_key, "") or "")
                if quiz_answer_is_correct(stored_answer, question_record):
                    score += 1
            percentage = round((score / len(quiz_questions)) * 100)
            score_column, percentage_column = st.columns(2)
            score_column.metric("Total score", f"{score} / {len(quiz_questions)}")
            percentage_column.metric("Percentage", f"{percentage}%")

            st.markdown("##### Review your answers")
            quiz_sources = current_quiz.get("sources", [])
            if not isinstance(quiz_sources, list):
                quiz_sources = []
            source_lookup = {
                source.get("citation_number"): source
                for source in quiz_sources
                if isinstance(source, dict)
            }

            for question_index, question_record in enumerate(quiz_questions):
                stored_answer_key = (
                    f"quiz_answer_{st.session_state['quiz_generation']}_{question_index}"
                )
                stored_answer = str(st.session_state.get(stored_answer_key, "") or "")
                answer_is_correct = quiz_answer_is_correct(
                    stored_answer,
                    question_record,
                )
                status_label = "Correct" if answer_is_correct else "Incorrect"

                with st.expander(
                    f"Question {question_index + 1} · {status_label}",
                    expanded=False,
                ):
                    st.markdown(f"**Question:** {question_record['question']}")
                    st.markdown(
                        "**Your answer:** "
                        f"{format_student_quiz_answer(stored_answer, question_record)}"
                    )
                    st.markdown(
                        f"**Correct answer:** {question_record['correct_answer']}"
                    )
                    if answer_is_correct:
                        st.success("Correct")
                    else:
                        st.error("Incorrect")
                    st.markdown(
                        "**Explanation:** "
                        f"{question_record.get('explanation', 'No explanation provided.')}"
                    )

                    citations = question_record.get("citation_numbers", [])
                    if isinstance(citations, list):
                        for citation_number in citations:
                            source = source_lookup.get(citation_number)
                            if source:
                                st.caption(
                                    f"Source [{citation_number}]: "
                                    f"{source.get('source', 'Unknown document')}, "
                                    f"page {source.get('page_number', '?')}"
                                )

        with st.expander("View quiz source passages", expanded=False):
            quiz_sources = current_quiz.get("sources", [])
            if not isinstance(quiz_sources, list):
                quiz_sources = []
            if not quiz_sources:
                st.caption("No quiz sources were returned.")
            for source in quiz_sources:
                if not isinstance(source, dict):
                    continue
                with st.container(border=True):
                    st.markdown(
                        f"**[{source.get('citation_number', '?')}] "
                        f"{source.get('source', 'Unknown document')} · "
                        f"Page {source.get('page_number', '?')}**"
                    )
                    source_text = str(source.get("text", ""))
                    st.write(source_text)

        st.caption(f"Generated with {current_quiz.get('model', 'Gemini')}")
    elif current_quiz and not current_quiz.get("error"):
        st.warning("The generated quiz data was incomplete. Please regenerate the quiz.")
    else:
        empty_state(
            "🧠",
            "Ready when you are",
            "Generate a quiz and practise one question at a time without the pressure.",
        )


if selected_feature == "Study Notes":
    st.subheader("Bring your ideas into focus")
    st.caption("Turn important concepts into calm, concise notes grouped by topic.")
    notes_topic = st.text_input(
        "Topic (optional)",
        placeholder="Leave blank to create notes from the documents broadly",
        key="study_notes_topic",
    )
    notes_control, notes_action = st.columns([2, 1])
    with notes_control:
        note_style = st.selectbox(
            "Note style",
            ["Structured", "Revision Sheet", "Key Concepts", "Question and Answer"],
            key="study_notes_style",
        )
    with notes_action:
        st.write("")
        generate_notes_clicked = st.button(
            "Generate Notes",
            disabled=not knowledge_is_ready,
            type="primary",
            use_container_width=True,
        )

    if not knowledge_is_ready:
        st.caption("Process your PDFs before creating study notes.")

    if generate_notes_clicked:
        # Remove the previous document-set output before starting a new request.
        st.session_state["latest_study_notes"] = None
        st.session_state["study_notes_error"] = None
        with st.spinner("Organizing your study notes..."):
            try:
                generated_notes = generate_study_notes(
                    topic=notes_topic,
                    note_style=note_style,
                    document_set_id=st.session_state["active_document_set_id"],
                )
                if not isinstance(generated_notes, dict):
                    raise ValueError(
                        "Study-note generation returned an invalid result."
                    )
                notes_content = generated_notes.get("content")
                if not isinstance(notes_content, str) or not notes_content.strip():
                    raise ValueError(
                        "Study-note generation returned empty content."
                    )
                if not result_sources_match_active_set(generated_notes):
                    raise ValueError(
                        "Internal data consistency error: these notes do not "
                        "belong to the active document set."
                    )
            except Exception as error:
                message = str(error).strip()
                if not message or message.lower() == "none":
                    message = (
                        "Study-note generation failed without a detailed error. "
                        "Check the terminal diagnostic output."
                    )
                if not getattr(error, "diagnostic_printed", False):
                    print(
                        "[Study Notes Error] "
                        f"stage=UI rendering {type(error).__name__}: "
                        f"{message[:300]}"
                    )
                st.session_state["study_notes_error"] = message
            else:
                st.session_state["latest_study_notes"] = generated_notes
                st.session_state["study_notes_error"] = None

    latest_notes = st.session_state["latest_study_notes"]
    if st.session_state["study_notes_error"]:
        st.error(st.session_state["study_notes_error"])
    if latest_notes and (
        not isinstance(latest_notes, dict)
        or not isinstance(latest_notes.get("content"), str)
        or not latest_notes["content"].strip()
        or not result_sources_match_active_set(latest_notes)
    ):
        message = (
            "Study-note generation returned invalid or inconsistent saved content."
        )
        print(
            "[Study Notes Error] "
            f"stage=UI rendering ValueError: {message}"
        )
        st.session_state["latest_study_notes"] = None
        st.session_state["study_notes_error"] = message
        st.error(message)
        latest_notes = None
    if latest_notes:
        if latest_notes.get("error"):
            st.error(latest_notes["error"])

        notes_content = str(latest_notes.get("content", "")).strip()
        if notes_content:
            saved_notes_topic = str(
                latest_notes.get("settings", {}).get("topic", "")
            ).strip()
            notes_title = saved_notes_topic or "Study Notes"
            with st.container(border=True):
                # Use the exact saved topic rather than an AI-created title.
                st.subheader(notes_title)
                st.caption(
                    latest_notes.get("settings", {}).get("note_style", "Study Notes")
                )
                st.divider()
                # Markdown preserves headings, lists, and question-answer layouts.
                st.markdown(notes_content)
            st.caption(f"Generated with {latest_notes.get('model', 'Gemini')}")

            with st.expander("View supporting sources"):
                note_sources = latest_notes.get("sources", [])
                if not isinstance(note_sources, list):
                    note_sources = []
                if not note_sources:
                    st.caption("No supporting sources were returned.")
                for source in note_sources:
                    if not isinstance(source, dict):
                        continue
                    with st.container(border=True):
                        st.markdown(
                            f"**[{source.get('citation_number', '?')}] "
                            f"{source.get('source', 'Unknown document')} · "
                            f"Page {source.get('page_number', '?')}**"
                        )
                        source_text = str(source.get("text", ""))
                        source_preview = source_text[:450] + (
                            "…" if len(source_text) > 450 else ""
                        )
                        st.write(source_preview)

            st.download_button(
                "Download Notes",
                data=f"# {notes_title}\n\n{notes_content}",
                file_name="studymate-notes.md",
                mime="text/markdown",
                use_container_width=True,
            )
        elif not latest_notes.get("error"):
            st.warning("No study-note content was returned. Please try again.")
    else:
        empty_state(
            "📚",
            "Your study space is ready",
            "Your notes will be organized here so revision feels clear and manageable.",
        )


# A short benefits section explains the experience without overwhelming the student.
st.markdown('<div class="section-title">How StudyMate Helps</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-note">Four simple tools to make studying feel more manageable.</div>',
    unsafe_allow_html=True,
)
help_one, help_two, help_three, help_four = st.columns(4)
with help_one:
    st.markdown(
        '<div class="help-card"><div class="help-icon">💬</div>'
        '<h4>Ask questions from PDFs</h4><p>Find clear answers inside your own material.</p></div>',
        unsafe_allow_html=True,
    )
with help_two:
    st.markdown(
        '<div class="help-card"><div class="help-icon">📝</div>'
        '<h4>Generate summaries</h4><p>Reduce long readings into manageable overviews.</p></div>',
        unsafe_allow_html=True,
    )
with help_three:
    st.markdown(
        '<div class="help-card"><div class="help-icon">🧠</div>'
        '<h4>Create quizzes</h4><p>Build confidence through low-pressure practice.</p></div>',
        unsafe_allow_html=True,
    )
with help_four:
    st.markdown(
        '<div class="help-card"><div class="help-icon">🌿</div>'
        '<h4>Turn notes into study points</h4><p>Keep important ideas focused and organized.</p></div>',
        unsafe_allow_html=True,
    )


st.markdown(
    '<footer class="footer">Built with Streamlit, Python, RAG and open-source AI tools.</footer>',
    unsafe_allow_html=True,
)