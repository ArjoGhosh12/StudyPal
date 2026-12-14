import os
import re
from dotenv import load_dotenv
import streamlit as st
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate
from chatbot_utility import get_chapter_list
from get_yt_video import get_yt_video_link


# Load environment variables
load_dotenv()
DEVICE = os.getenv("DEVICE", "cpu")

working_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(working_dir)

subjects_list = ["Biology", "Physics", "Chemistry"]


# ---------------------------------------------------------
# FORMAT CHATBOT RESPONSES
# Applied to ALL questions, including quizzes
# ---------------------------------------------------------

def format_response(text):

    cmd = r"\\(?:frac|dfrac|sqrt|sum|int|oint|lim|vec|hat|mu|epsilon|varepsilon|pi|alpha|beta|theta|lambda|omega|phi|Delta|left|begin|times|cdot)(?![A-Za-z])"

    def display(body, indent=""):
        lines = [line.strip() for line in body.strip().split("\n") if line.strip()]
        block = ["$$", *lines, "$$"]
        return "\n\n" + "\n".join(indent + line for line in block) + "\n\n"

    # Remove stray backslash line breaks (but keep LaTeX "\\" row breaks).
    text = re.sub(r"(?<!\\)\\[ \t]*\n", "\n", text)

    # \( ... \) becomes inline math.
    text = re.sub(r"(?<!\\)\\\((.+?)\\\)", lambda m: "$" + m.group(1).strip() + "$", text, flags=re.DOTALL)

    # Split into code, existing math and plain text.
    parts = re.split(
        r"(```.*?```|`[^`\n]*`|\$\$.*?\$\$|(?<!\\)\\\[.*?\\\]|(?<![\\$])\$(?!\$)[^$\n]+?\$)",
        text,
        flags=re.DOTALL
    )

    for i, part in enumerate(parts):
        # Indentation before this block, so equations stay inside lists.
        before = parts[i - 1].rsplit("\n", 1)[-1] if i else ""
        indent = before if before.isspace() else ""

        if i % 2:
            if part.startswith("$$"):
                parts[i] = display(part[2:-2], indent)
            elif part.startswith("\\["):
                parts[i] = display(part[2:-2], indent)
            elif part.startswith("$"):
                parts[i] = "$" + part[1:-1].strip() + "$"
            continue

        # A line wrapped in [ ... ] that holds LaTeX is a display equation.
        part = re.sub(
            r"^([ \t]*)\[[ \t]*\n?((?:(?!\n\n).)*?)\n?[ \t]*\][ \t]*$",
            lambda m: display(m.group(2), m.group(1)) if re.search(cmd, m.group(2)) else m.group(0),
            part,
            flags=re.MULTILINE | re.DOTALL
        )

        # (R_1), (n_{air}), (\frac{1}{u}) become inline math. Links are skipped.
        part = re.sub(
            r"(?<![\]\\A-Za-z])\(([^()\n$]*(?:\\[A-Za-z]+|_[A-Za-z0-9{]|\^)[^()\n$]*)\)",
            lambda m: "$" + m.group(1).strip() + "$",
            part
        )
        parts[i] = part

    return re.sub(r"\n{3,}", "\n\n", "".join(parts)).strip()


# ---------------------------------------------------------
# VECTOR DATABASE PATH
# ---------------------------------------------------------


def get_vector_db_path(chapter, subject):

    subject_name = subject.lower()

    if chapter == "All Chapters":

        candidates = [
            os.path.join(
                parent_dir,
                "vector_db",
                f"class12_{subject_name}_vector_db"
            ),
            os.path.join(
                parent_dir,
                "vector_db",
                f"class_12_{subject_name}_vector_db"
            )
        ]

        for path in candidates:
            if os.path.isdir(path):
                return path

        raise FileNotFoundError(
            f"No vector database found for {subject}.\n"
            f"Checked paths:\n{candidates}"
        )

    # Individual chapter database
    vector_db_path = os.path.join(
        parent_dir,
        "chapters_vector_db",
        chapter
    )

    if not os.path.isdir(vector_db_path):
        raise FileNotFoundError(
            f"Chapter database not found: {vector_db_path}"
        )

    return vector_db_path



# ---------------------------------------------------------
# SETUP CHAT CHAIN
# ---------------------------------------------------------

def setup_chain(selected_chapter, selected_subject):

    vector_db_path = get_vector_db_path(
        selected_chapter,
        selected_subject
    )

    if not os.path.isdir(vector_db_path):
        raise FileNotFoundError(
            f"Vector database not found: {vector_db_path}"
        )

    embeddings = HuggingFaceEmbeddings(
        model_kwargs={"device": DEVICE}
    )

    vectorstore = Chroma(
        persist_directory=vector_db_path,
        embedding_function=embeddings
    )

    chunk_count = vectorstore._collection.count()

    print("Subject:", selected_subject)
    print("Chapter:", selected_chapter)
    print("Database:", vector_db_path)
    print("Stored chunks:", chunk_count)

    if chunk_count == 0:
        raise ValueError(
            f"No documents found in the vector database: {vector_db_path}"
        )

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0
    )

    memory = ConversationBufferMemory(
        llm=llm,
        output_key="answer",
        memory_key="chat_history",
        return_messages=True
    )

    # Formatting prompt for ALL chatbot responses
    qa_prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=r"""
        You are StudyPal, a Class 12 educational tutor.

        Answer the student's question using the provided chapter context.

        FORMATTING RULES:

        1. Always use proper Markdown formatting.
        2. Use ## for major sections and ### for subsections.
        3. Use **bold** for important terms and keywords.
        4. Use numbered lists for step-by-step explanations.
        5. Use bullet points for important concepts.
        6. Keep paragraphs short and readable.
        7. Put every MCQ option on a separate line.
        8. Never put the entire response inside a code block.
        9. Do not generate YouTube links or video references.
        10. Use actual Markdown headings, lists and emphasis.

        MATHEMATICAL FORMATTING:

        1. Use LaTeX for all mathematical expressions.
        2. Use single dollar signs for inline mathematics.

        Example:
        The capacitive reactance is $X_C = \frac{{1}}{{\omega C}}$.

        3. Use double dollar signs for standalone equations.

        Example:

        $$
        X_C = \frac{{1}}{{2\pi fC}}
        $$

        4. Never enclose mathematical equations in square brackets.
        5. Never write LaTeX expressions as ordinary unformatted text.
        6. Do not use parentheses as mathematical delimiters.
        7. Ensure every equation has matching opening and closing delimiters.
        8. Use LaTeX for variables, subscripts, superscripts and Greek letters.

        CONTENT RULES:

        1. Explain concepts in a beginner-friendly manner.
        2. Use the retrieved context as the primary source.
        3. If the answer is not available in the context, clearly mention it.
        4. Do not invent facts or equations.
        5. If the question is outside the selected chapter, clearly distinguish
        general knowledge from information retrieved from the chapter.

        Chapter Context:
        {context}

        Student Question:
        {question}

        Answer:
        """
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        memory=memory,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 3}
        ),
        return_source_documents=True,
        get_chat_history=lambda h: h,
        verbose=True,
        combine_docs_chain_kwargs={
            "prompt": qa_prompt
        }
    )

    return chain


# ---------------------------------------------------------
# UI THEME
# ---------------------------------------------------------

SUBJECT_UI = {
    None: (
        "#5B5BD6",
        "#A5A5FF",
        "What are we cracking today?",
        "Pick a Class 12 subject to load your chapter notes and practice prompts."
    ),
    "Biology": (
        "#127A52",
        "#52D6A0",
        "Let's explore living things",
        "Cells, genes, ecosystems and more."
    ),
    "Physics": (
        "#2457D6",
        "#7FA8FF",
        "Let's work out how it moves",
        "Fields, waves, optics and more."
    ),
    "Chemistry": (
        "#B02E7C",
        "#FF8AC9",
        "Let's see what reacts",
        "Bonds, solutions, organics and more."
    ),
}

EXAMPLES = {
    "Biology": [
        "Explain DNA replication step by step",
        "How does natural selection work?",
        "Quiz me on this chapter"
    ],
    "Physics": [
        "Why does light bend in a prism?",
        "Derive the lens maker's formula",
        "Quiz me on this chapter"
    ],
    "Chemistry": [
        "What makes SN1 different from SN2?",
        "Explain Raoult's law simply",
        "Quiz me on this chapter"
    ],
}

AVATARS = {
    "user": "🧑‍🎓",
    "assistant": "🔬"
}


def use_suggestion(text):
    st.session_state.pending_prompt = text


# ---------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------

def inject_css(dark, subject, has_messages):

    light_accent, dark_accent, _, _ = SUBJECT_UI[subject]
    accent = dark_accent if dark else light_accent

    bg, panel, ink, muted, line = (
        ("#121829", "#1C2440", "#EEF1FF", "#A9B1D0", "#323C63")
        if dark
        else ("#F2F5FC", "#FFFFFF", "#17203A", "#56607D", "#D5DCEE")
    )

    overflow_rule = (
        "overflow: hidden; height: 100vh;"
        if not has_messages
        else "min-height: 100vh;"
    )

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=Atkinson+Hyperlegible:wght@400;700&display=swap');

    :root {{
        --bg:{bg};
        --panel:{panel};
        --ink:{ink};
        --muted:{muted};
        --line:{line};
        --accent:{accent};
        color-scheme:{'dark' if dark else 'light'};
    }}

    .stApp {{
        background:radial-gradient(circle at 90% 0%, color-mix(in srgb,var(--accent) 22%,transparent), transparent 45%), var(--bg);
        color:var(--ink);
        {overflow_rule}
    }}

    .stApp, .stApp p, .stApp li, .stApp label,
    .stApp input, .stApp textarea {{
        font-family:'Atkinson Hyperlegible',sans-serif;
    }}

    .stApp h1, .stApp h2, .stApp h3 {{
        font-family:'Bricolage Grotesque',sans-serif;
        color:var(--ink);
    }}

    .stApp p, .stApp li, .stApp label,
    .stApp td, .stApp th, .stApp summary {{
        color:var(--ink);
    }}

    header[data-testid="stHeader"] {{
        background:transparent;
        height:2rem;
    }}

    #MainMenu, footer {{
        visibility:hidden;
    }}

    .block-container {{
        max-width:100%;
        padding:1.35rem clamp(1rem,4vw,3.5rem) 5.5rem !important;
    }}

    .block-container [data-testid="stVerticalBlock"] {{
        gap:.7rem;
    }}

    .brand-row {{
        display:flex;
        align-items:center;
        gap:.65rem;
        flex-wrap:wrap;
    }}

    .brand-title {{
        font-family:'Bricolage Grotesque',sans-serif;
        font-size:1.5rem;
        font-weight:800;
        margin:0;
        line-height:2.2rem;
    }}

    .grade-pill {{
        display:inline-block;
        font-size:.78rem;
        font-weight:700;
        letter-spacing:.04em;
        text-transform:uppercase;
        color:var(--accent);
        background:color-mix(in srgb,var(--accent) 14%,var(--panel));
        border:1px solid color-mix(in srgb,var(--accent) 35%,var(--line));
        border-radius:999px;
        padding:.18rem .65rem;
    }}

    [data-testid="stToggle"] {{
        display:flex;
        justify-content:flex-end;
        padding-top:.25rem;
    }}

    .hero {{
        display:flex;
        align-items:center;
        justify-content:space-between;
        gap:1.5rem;
        padding:clamp(1rem,2.4vh,1.7rem) 2rem;
        margin:0;
        border-radius:22px;
        background:var(--panel);
        border:1px solid var(--line);
        box-shadow:0 8px 24px color-mix(in srgb,var(--ink) 4%,transparent);
    }}

    .hero h1 {{
        font-size:clamp(1.6rem,3.5vw,2.75rem);
        line-height:1.1;
        margin:0;
        padding:0;
    }}

    .stApp .hero p {{
        color:var(--muted);
        font-size:1.05rem;
        margin:.42rem 0 0;
    }}

    .atom {{
        position:relative;
        width:180px;
        height:180px;
        flex:none;
        zoom:.65;
    }}

    .atom i {{
        position:absolute;
        inset:58px 0;
        border:2px solid var(--accent);
        border-radius:50%;
        transform:rotate(var(--r));
    }}

    .atom i::after {{
        content:"";
        position:absolute;
        width:12px;
        height:12px;
        border-radius:50%;
        background:var(--accent);
        offset-path:ellipse(50% 50%);
        animation:orbit 5s linear infinite;
    }}

    .atom b {{
        position:absolute;
        inset:70px;
        border-radius:50%;
        background:var(--accent);
    }}

    @keyframes orbit {{
        to {{offset-distance:100%;}}
    }}

    @media (prefers-reduced-motion:reduce) {{
        .atom i::after {{animation:none;}}
    }}

    @media (max-width:700px) {{
        .atom {{display:none;}}
        .hero {{padding:1.2rem;}}
    }}

    .grid {{
        display:grid;
        grid-template-columns:repeat(3,1fr);
        gap:1rem;
    }}

    @media (max-width:768px) {{
        .grid {{grid-template-columns:1fr;}}
    }}

    .tile {{
        background:var(--panel);
        border:1px solid var(--line);
        border-top:5px solid var(--c,var(--accent));
        border-radius:16px;
        padding:clamp(.9rem,2vh,1.25rem) 1.25rem;
        font-size:1rem;
    }}

    .tile strong {{
        display:block;
        font-family:'Bricolage Grotesque',sans-serif;
        font-size:1.25rem;
        margin-bottom:.25rem;
    }}

    .stButton button {{
        width:100%;
        min-height:clamp(3.6rem,8vh,4.8rem);
        background:var(--panel);
        color:var(--ink);
        border:1px solid var(--line);
        border-top:5px solid var(--accent);
        border-radius:16px;
        font-weight:700;
        transition:transform .15s,border-color .15s;
        padding:.5rem 1rem;
    }}

    .stButton button:hover:enabled {{
        transform:translateY(-2px);
        border-color:var(--accent);
        color:var(--ink);
    }}

    .stButton button:focus-visible {{
        outline:3px solid var(--accent);
    }}

    [data-testid="stSelectbox"] label {{
        font-weight:700 !important;
        font-size:.92rem !important;
        color:var(--ink) !important;
    }}

    [data-baseweb="select"] > div,
    [data-testid="stSelectbox"] [role="group"] {{
        background:var(--panel) !important;
        border:1.5px solid var(--line) !important;
        color:var(--ink) !important;
        border-radius:12px !important;
        min-height:2.85rem;
    }}

    [data-baseweb="select"] > div:focus-within {{
        border-color:var(--accent) !important;
    }}

    [data-baseweb="select"] *,
    [data-testid="stSelectbox"] input,
    [data-testid="stSelectbox"] button {{
        background:transparent !important;
        color:var(--ink) !important;
        -webkit-text-fill-color:var(--ink);
    }}

    [data-baseweb="select"] [aria-hidden="true"] {{
        color:var(--muted) !important;
        -webkit-text-fill-color:var(--muted);
    }}

    [data-testid="stSelectbox"] svg {{
        color:var(--ink);
    }}

    [data-baseweb="popover"] ul,
    [role="listbox"],
    [role="option"],
    [data-testid="stSelectboxVirtualDropdown"],
    [data-testid="stSelectboxVirtualDropdown"] [role="listbox"] {{
        background:var(--panel) !important;
        color:var(--ink) !important;
    }}

    [role="option"]:hover,
    [role="option"][aria-selected="true"] {{
        background:color-mix(in srgb,var(--accent) 16%,var(--panel)) !important;
    }}

    [data-testid="stChatMessage"] {{
        background:var(--panel);
        border:1px solid var(--line);
        border-radius:16px;
        padding:1rem;
    }}

    [data-testid="stChatMessage"][aria-label="Chat message from user"],
    [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {{
        background:color-mix(in srgb,var(--accent) 14%,var(--panel));
    }}

    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li {{
        line-height:1.6;
        max-width:85ch;
    }}

    [data-testid="stAlert"] > div,
    [data-testid="stAlertContainer"] {{
        background:color-mix(in srgb,var(--accent) 12%,var(--panel));
        border:1px solid var(--line);
        border-radius:14px;
        color:var(--ink);
    }}

    .stApp a {{
        color:var(--accent);
        font-weight:700;
        word-break:break-word;
    }}

    .stApp pre, .stApp code {{
        background:var(--bg);
        color:var(--ink);
    }}

    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {{
        background:var(--bg);
        padding-top:.4rem;
        padding-bottom:.8rem;
    }}

    [data-testid="stChatInput"] {{
        background:transparent !important;
        border:0 !important;
    }}

    [data-testid="stChatInput"] > div {{
        background:var(--panel) !important;
        border:2px solid var(--accent) !important;
        border-radius:16px;
        overflow:hidden;
    }}

    [data-testid="stChatInput"] > div div {{
        background:transparent !important;
        border-color:transparent !important;
    }}

    [data-testid="stChatInput"] textarea {{
        background:transparent;
        color:var(--ink);
        caret-color:var(--ink);
        -webkit-text-fill-color:var(--ink);
    }}

    [data-testid="stChatInput"] textarea::placeholder {{
        color:var(--muted);
        -webkit-text-fill-color:var(--muted);
    }}

    [data-testid="stChatInput"] button {{
        color:var(--accent) !important;
    }}
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <style>
    header[data-testid="stHeader"] { pointer-events:none; }
    header[data-testid="stHeader"] button, header[data-testid="stHeader"] a { pointer-events:auto; color:var(--ink); }
    .block-container { padding-top:2.2rem !important; }

    .st-key-theme_btn button {
        width:auto; min-height:2.6rem; padding:.4rem 1.1rem;
        border:1.5px solid var(--accent); border-radius:999px;
        background:color-mix(in srgb,var(--accent) 12%,var(--panel));
        box-shadow:0 4px 14px color-mix(in srgb,var(--accent) 25%,transparent);
    }
    .st-key-theme_btn button p { white-space:nowrap; font-weight:700; }
    .st-key-theme_btn button:hover:enabled { background:color-mix(in srgb,var(--accent) 24%,var(--panel)); }

    .stButton button:disabled { background:var(--panel) !important; color:var(--muted) !important; opacity:.65; }
    .stApp [data-testid="stCaptionContainer"] p, [data-testid="stSpinner"] * { color:var(--muted) !important; }
    [data-baseweb="popover"] > div, [data-baseweb="menu"], [data-testid="stTooltipContent"] {
        background:var(--panel) !important; color:var(--ink) !important;
    }
    [data-testid="stTooltipContent"] *, [role="option"] * { color:var(--ink) !important; }
    [data-testid="stTooltipIcon"] svg { color:var(--muted); stroke:var(--muted); }
    [data-testid="stChatInput"] textarea:disabled::placeholder { color:var(--muted); }
    .stApp h4, .stApp h5, .stApp h6, .stApp strong, .stApp blockquote { color:var(--ink); }
    .stApp table, .stApp th, .stApp td, .stApp hr { border-color:var(--line) !important; }

    .stApp .katex { color:var(--ink); font-size:1.08em; }
    .stApp .katex-display {
        overflow-x:auto; overflow-y:hidden; padding:.6rem .8rem; margin:.6rem 0;
        background:color-mix(in srgb,var(--accent) 7%,var(--panel)); border-radius:12px;
    }
    </style>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# STREAMLIT PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="StudyPal",
    page_icon="🌀",
    layout="wide"
)


# Initialize chat history and video history

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "video_history" not in st.session_state:
    st.session_state.video_history = []


# Top Header Bar with Brand & Dark/Light Mode Toggle

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False


def toggle_theme():
    st.session_state.dark_mode = not st.session_state.dark_mode


toggle_col, brand_col = st.columns([1, 5], vertical_alignment="center")

with toggle_col:
    st.button(
        "☀️ Light mode" if st.session_state.dark_mode else "🌙 Dark mode",
        key="theme_btn",
        on_click=toggle_theme
    )

# with brand_col:
#     st.markdown(
#         '<div class="brand-row">'
#         '<div class="brand-title">📚 Study Pal</div>'
#         '</div>',
#         unsafe_allow_html=True
#     )

dark_mode = st.session_state.dark_mode


hero_slot = st.empty()

subject_col, chapter_col = st.columns(2)

with subject_col:
    selected_subject = st.selectbox(
        label="",
        options=subjects_list,
        index=None,
        placeholder="Choose Biology, Physics, or Chemistry...",
        help="Select a Class 12 subject to unlock chapters and study prompts."
    )


# Reset chapter & conversation state if the subject changes
if st.session_state.get("selected_subject") != selected_subject:
    st.session_state.selected_subject = selected_subject
    st.session_state.pop("selected_chapter", None)
    st.session_state.pop("chat_chain", None)
    st.session_state.pop("pending_prompt", None)
    st.session_state.chat_history = []
    st.session_state.video_history = []


has_messages = (
    bool(st.session_state.chat_history)
    or ("pending_prompt" in st.session_state)
)

inject_css(dark_mode, selected_subject, has_messages)

_, _, headline, tagline = SUBJECT_UI[selected_subject]

hero_slot.markdown(
    f'<div class="hero"><div><h1>{headline}</h1><p>{tagline}</p></div>'
    '<div class="atom"><i style="--r:0deg"></i><i style="--r:60deg"></i><i style="--r:120deg"></i><b></b></div></div>',
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# CHAPTER SELECTION AND CHAIN INITIALIZATION
# ---------------------------------------------------------

if selected_subject:

    with chapter_col:

        chapter_list = get_chapter_list(selected_subject) + ["All Chapters"]

        selected_chapter = st.selectbox(
            label="",
            options=chapter_list,
            index=0
        )

        if selected_chapter:

            # Reset chat_chain if chapter changes
            if (
            st.session_state.get('selected_chapter') != selected_chapter
            or st.session_state.get('selected_subject') != selected_subject
        ):
                with st.spinner("Opening your chapter..."):

                    st.session_state.chat_chain = setup_chain(
                        selected_chapter,
                        selected_subject
                    )

            st.session_state.selected_chapter = selected_chapter
            st.session_state.selected_subject = selected_subject
else:
    with chapter_col:
        st.selectbox(
            label="",
            options=[],
            index=None,
            placeholder="Select a subject first",
            disabled=True
        )


# ---------------------------------------------------------
# WELCOME PANEL
# ---------------------------------------------------------

welcome_slot = st.empty()

if (
    not st.session_state.chat_history
    and "pending_prompt" not in st.session_state
):

    with welcome_slot.container():

        if selected_subject:

            for col, text in zip(
                st.columns(3),
                EXAMPLES[selected_subject]
            ):

                col.button(
                    text,
                    key=f"suggest_{text}",
                    on_click=use_suggestion,
                    args=(text,),
                    disabled="chat_chain" not in st.session_state
                )

        else:

            tiles = "".join(
                f'<div class="tile" style="--c:{ui[1] if dark_mode else ui[0]}"><strong>{name}</strong>{ui[3]}</div>'
                for name, ui in SUBJECT_UI.items()
                if name
            )

            st.markdown(
                f'<div class="grid">{tiles}</div>',
                unsafe_allow_html=True
            )


# ---------------------------------------------------------
# DISPLAY PREVIOUS MESSAGES
# ---------------------------------------------------------

for idx, message in enumerate(st.session_state.chat_history):

    with st.chat_message(
        message["role"],
        avatar=AVATARS[message["role"]]
    ):

        st.markdown(
            message["content"],
            unsafe_allow_html=False
        )

        # Show video references if present for assistant messages

        if (
            message["role"] == "assistant"
            and idx < len(st.session_state.video_history)
        ):

            video_refs = st.session_state.video_history[idx]

            if video_refs:

                st.subheader("Video References")

                for col, (title, link) in zip(
                    st.columns(len(video_refs)),
                    video_refs
                ):

                    col.info(f"**{title}**\n\n[Watch on YouTube]({link})")


# ---------------------------------------------------------
# USER INPUT
# ---------------------------------------------------------

typed_input = st.chat_input(
    "Ask AI",
    disabled="chat_chain" not in st.session_state
)

user_input = typed_input or st.session_state.pop(
    "pending_prompt",
    None
)


# ---------------------------------------------------------
# PROCESS USER QUESTION
# ---------------------------------------------------------

if user_input:

    if typed_input:
        welcome_slot.empty()

    st.session_state.chat_history.append({
        "role": "user",
        "content": user_input
    })

    st.session_state.video_history.append(None)

    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(user_input)


    with st.chat_message("assistant", avatar=AVATARS["assistant"]):

        with st.spinner("Thinking it through..."):

            # Detect quiz requests

            is_quiz = any(
                word in user_input.lower()
                for word in [
                    "quiz",
                    "test me",
                    "practice questions",
                    "mcq"
                ]
            )

            if is_quiz:

                enhanced_question = f"""
The student wants to take a quiz on {selected_subject},
chapter: {selected_chapter}.

Use the retrieved chapter content to generate EXACTLY 5
multiple-choice questions.

Requirements:
1. Generate 5 different questions.
2. Each question must have 4 options: A, B, C, D.
3. Cover different concepts from the chapter.
4. Include numerical and conceptual questions where relevant.
5. Do not reveal the correct answers yet.
6. Ask the student to answer Question 1 first.
7. Do not generate YouTube links or video references.
8. Use clean Markdown formatting.
9. Use $...$ for inline mathematical expressions.
10. Use $$...$$ for standalone mathematical equations.
11. Never enclose equations in square brackets.
12. Put each answer option on a separate line.

Example inline equation:
$X_C = \\frac{{1}}{{\\omega C}}$

Example standalone equation:

$$
X_C = \\frac{{1}}{{2 \\pi f C}}
$$

Original request: {user_input}
"""

            else:
                enhanced_question = user_input


            # Get chatbot response

            response = st.session_state.chat_chain({
                "question": enhanced_question
            })

            # Apply formatting to EVERY response
            formatted_answer = format_response(
                response["answer"]
            )

            # Display formatted answer
            st.markdown(
                formatted_answer,
                unsafe_allow_html=False
            )


        # -------------------------------------------------
        # YOUTUBE VIDEO SEARCH
        # -------------------------------------------------

        # Search based primarily on the CURRENT question

        search_query = (
            f"{user_input.strip()} "
            f"Class 12 {selected_subject} "
            "educational explanation"
        )

        print("YouTube Search Query:", search_query)

        video_refs = []

        try:

            with st.spinner("Finding relevant videos..."):

                video_titles, video_links = get_yt_video_link(
                    search_query,
                    limit=5
                )

            video_refs = list(
                zip(video_titles, video_links)
            )[:3]

        except Exception as e:

            print(f"Video search failed: {e}")


        # Display video references ONLY ONCE

        if video_refs:

            st.subheader("Video References")

            for col, (title, link) in zip(
                st.columns(len(video_refs)),
                video_refs
            ):

                col.info(f"**{title}**\n\n[Watch on YouTube]({link})")

        else:

            st.caption("No videos found for this question.")


        # -------------------------------------------------
        # SAVE ASSISTANT RESPONSE AND VIDEO REFERENCES
        # -------------------------------------------------

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": formatted_answer
        })

        st.session_state.video_history.append(video_refs)