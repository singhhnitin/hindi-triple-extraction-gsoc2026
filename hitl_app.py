"""
hitl_app.py
-----------
Human-in-the-Loop annotation interface for Hindi relational triple extraction.
Reviewers can Accept, Reject, or Edit model-extracted triples.
Outputs structured JSONL corrections ready for fine-tuning retraining.

Part of: hindi-triple-extraction-gsoc2026
Author : Nitin Singh (singhhnitin) — GSoC 2026 DBpedia Hindi Chapter

Run with:
    streamlit run src/hitl_app.py
"""

import streamlit as st
import json
from datetime import datetime

st.set_page_config(
    page_title="Hindi Triple Feedback UI",
    page_icon="🔍",
    layout="wide"
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-box { background: #f0f4ff; border-radius: 8px; padding: 12px; }
    .error-badge { background: #fff3cd; border-radius: 4px; padding: 2px 8px;
                   font-size: 0.85em; font-weight: bold; }
    .gold-badge  { background: #d4edda; border-radius: 4px; padding: 2px 8px;
                   font-size: 0.85em; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

st.title("🔍 Hindi Relational Triple Extraction")
st.markdown("**Human-in-the-Loop Feedback Interface** | DBpedia Hindi Chapter — GSoC 2026")
st.divider()

# ── Data ─────────────────────────────────────────────────────────────────────
EXTRACTED_DATA = [
    {
        "sentence":      "ताजमहल का निर्माण शाहजहाँ ने करवाया था।",
        "subject":       "ताजमहल",
        "predicate":     "का निर्माण",
        "object":        "शाहजहाँ",
        "gold_predicate":"dbo:builder",
        "error_type":    "Predicate Normalization Failure",
        "confidence":    0.743,
    },
    {
        "sentence":      "अमिताभ बच्चन का जन्म इलाहाबाद में हुआ था।",
        "subject":       "अमिताभ बच्चन",
        "predicate":     "was born in",
        "object":        "इलाहाबाद",
        "gold_predicate":"dbo:birthPlace",
        "error_type":    "Language Mixing",
        "confidence":    0.812,
    },
    {
        "sentence":      "भारत की राजधानी नई दिल्ली है।",
        "subject":       "भारत",
        "predicate":     "है",
        "object":        "नई दिल्ली",
        "gold_predicate":"dbo:capital",
        "error_type":    "Implicit Relation Error",
        "confidence":    0.691,
    },
    {
        "sentence":      "सचिन तेंदुलकर मुंबई में पैदा हुए थे।",
        "subject":       "सचिन तेंदुलकर",
        "predicate":     "was born in",
        "object":        "मुंबई",
        "gold_predicate":"dbo:birthPlace",
        "error_type":    "Language Mixing",
        "confidence":    0.798,
    },
    {
        "sentence":      "महात्मा गांधी का जन्म पोरबंदर में हुआ था।",
        "subject":       "महात्मा गांधी",
        "predicate":     "जन्म हुआ",
        "object":        "पोरबंदर",
        "gold_predicate":"dbo:birthPlace",
        "error_type":    "Predicate Normalization Failure",
        "confidence":    0.667,
    },
]

ERROR_TYPES = [
    "Predicate Normalization Failure",
    "Language Mixing",
    "Implicit Relation Error",
    "Argument Span Error",
    "Missing Triple",
    "Correct — No Error",
]

# ── Session state ─────────────────────────────────────────────────────────────
if "feedback"  not in st.session_state: st.session_state.feedback  = []
if "current"   not in st.session_state: st.session_state.current   = 0
if "reviewer"  not in st.session_state: st.session_state.reviewer  = ""

# ── Reviewer ID ───────────────────────────────────────────────────────────────
if not st.session_state.reviewer:
    with st.container():
        st.subheader("👤 Reviewer Setup")
        name = st.text_input("Enter your name to begin:", placeholder="e.g. Nitin")
        if st.button("Start Review", type="primary") and name:
            st.session_state.reviewer = name
            st.rerun()
    st.stop()

# ── Progress ──────────────────────────────────────────────────────────────────
total   = len(EXTRACTED_DATA)
current = st.session_state.current

col_prog, col_reviewer = st.columns([4, 1])
with col_prog:
    st.progress(current / total, text=f"Progress: {current}/{total} sentences reviewed")
with col_reviewer:
    st.caption(f"Reviewer: **{st.session_state.reviewer}**")

# ── Review interface ──────────────────────────────────────────────────────────
if current < total:
    item = EXTRACTED_DATA[current]

    # Sentence
    st.subheader("📝 Source Sentence")
    st.info(f"**{item['sentence']}**")

    # Confidence badge
    conf  = item["confidence"]
    color = "🟢" if conf >= 0.75 else "🟡" if conf >= 0.45 else "🔴"
    st.caption(f"{color} Alignment confidence: **{conf:.3f}** "
               f"{'(above threshold)' if conf >= 0.45 else '(FLAGGED for review)'}")

    # Extracted triple
    st.subheader("🤖 Model Extracted Triple")
    c1, c2, c3 = st.columns(3)
    c1.metric("Subject",   item["subject"])
    c2.metric("Predicate", item["predicate"])
    c3.metric("Object",    item["object"])

    # Gold reference
    st.subheader("🏷️ Reference")
    ca, cb = st.columns(2)
    ca.success(f"Gold property: **{item['gold_predicate']}**")
    cb.warning(f"Detected error: `{item['error_type']}`")

    st.divider()

    # Reviewer input
    st.subheader("✏️ Your Correction")
    col_left, col_right = st.columns(2)

    with col_left:
        decision = st.radio(
            "Review Decision:",
            ["✅ Accept", "❌ Reject", "✏️ Edit"],
            horizontal=True,
        )
        error_label = st.selectbox("Confirm / update error type:", ERROR_TYPES,
                                   index=ERROR_TYPES.index(item["error_type"]))
        notes = st.text_area("Optional notes:", placeholder="Any additional context...",
                             height=80)

    with col_right:
        corrected_subject   = st.text_input("Subject:",
                                            value=item["subject"])
        corrected_predicate = st.text_input("Corrected Predicate (DBpedia property):",
                                            value=item["gold_predicate"])
        corrected_object    = st.text_input("Object:",
                                            value=item["object"])

    if st.button("Submit and Next →", type="primary"):
        st.session_state.feedback.append({
            "id":        current + 1,
            "sentence":  item["sentence"],
            "original":  {
                "subject":   item["subject"],
                "predicate": item["predicate"],
                "object":    item["object"],
            },
            "corrected": {
                "subject":   corrected_subject,
                "predicate": corrected_predicate,
                "object":    corrected_object,
            },
            "decision":   decision.split(" ", 1)[-1],   # strip emoji
            "error_type": error_label,
            "confidence": conf,
            "notes":      notes,
            "reviewer":   st.session_state.reviewer,
            "timestamp":  datetime.utcnow().isoformat() + "Z",
        })
        st.session_state.current += 1
        st.rerun()

# ── Results screen ────────────────────────────────────────────────────────────
else:
    st.success("✅ All sentences reviewed!")
    st.balloons()

    decisions = [f["decision"] for f in st.session_state.feedback]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Reviewed", len(st.session_state.feedback))
    c2.metric("Accepted",       decisions.count("Accept"))
    c3.metric("Edited",         decisions.count("Edit"))
    c4.metric("Rejected",       decisions.count("Reject"))

    st.subheader("📄 Generated JSONL Feedback Data")
    st.caption("This output is ready for direct fine-tuning retraining.")
    jsonl = "\n".join(
        json.dumps(f, ensure_ascii=False) for f in st.session_state.feedback
    )
    st.code(jsonl, language="json")

    st.download_button(
        label="⬇️ Download feedback.jsonl",
        data=jsonl,
        file_name="feedback.jsonl",
        mime="application/json",
    )

    if st.button("🔄 Reset and review again"):
        st.session_state.current  = 0
        st.session_state.feedback = []
        st.rerun()
