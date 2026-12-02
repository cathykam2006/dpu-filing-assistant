"""DPU Filing Assistant: drag in public utility filings, ask questions, and run discovery tasks
(key figures with automatic checks, draft information requests, response tracking, filing
comparison) with every result traced to the page it came from."""
from __future__ import annotations

import hashlib
import importlib
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

_RAG = ["answer", "compliance", "discovery", "evaluate", "ingest", "irformat", "llm", "rules", "schedules", "search",
        "verify"]


def _load_rag():
    """Import the rag package. If a code reload after a push left it half-loaded (KeyError 'rag.x',
    or a module that is None), clear every rag module and import them fresh instead of failing."""
    try:
        return [importlib.import_module(f"rag.{m}") for m in _RAG]
    except (KeyError, AttributeError, ImportError):
        for name in [n for n in list(sys.modules) if n == "rag" or n.startswith("rag.")]:
            sys.modules.pop(name, None)
        importlib.invalidate_caches()
        return [importlib.import_module(f"rag.{m}") for m in _RAG]


answer, compliance, discovery, evaluate, ingest, irformat, llm, rules, schedules, search, verify = _load_rag()

st.set_page_config(page_title="DPU Filing Assistant", page_icon=":material/description:", layout="wide")

# ------------------------------------------------------------------ look (styling only)
OX, OX_DARK, PAPER, RULE, INK_, MUTE_ = "#005EA2", "#1A4480", "#F7F9FA", "#DFE1E2", "#1B1B1B", "#565C65"
NAVY_ = "#162E51"
DOC_ICON_ = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64' fill='none'%3E%3Ccircle cx='32' cy='32' r='31' fill='%23E7F2F8'/%3E%3Crect x='22' y='14' width='22' height='29' rx='3' fill='%23fff' stroke='%23A9AEB1' stroke-width='2'/%3E%3Crect x='17' y='19' width='22' height='29' rx='3' fill='%23fff' stroke='%23005EA2' stroke-width='2.4'/%3E%3Cpath d='M22 27h12M22 32h12M22 37h8' stroke='%23A9AEB1' stroke-width='2' stroke-linecap='round'/%3E%3Ccircle cx='44' cy='45' r='9' fill='%23005EA2'/%3E%3Cpath d='M44 49.5v-9m0 0-3.5 3.5m3.5-3.5 3.5 3.5' stroke='%23fff' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E"
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700;800&display=swap');
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button, .stApp td, .stApp th,
.stApp summary, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp [data-baseweb="select"] div {{
  font-family: 'Public Sans', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1240px; padding-top: 3.2rem; }}
[data-testid="stDeployButton"], [data-testid="stAppDeployButton"] {{ display: none; }}
.stApp h2, .stApp h3 {{ letter-spacing: -.015em; color: {INK_}; }}

/* letterhead header */
.lhead {{ position: relative; border: 1px solid {RULE}; border-radius: 6px; padding: 28px 32px 22px; background: #FFFFFF;
         overflow: hidden; margin-bottom: 8px; }}
.lhead::before {{ content: ""; position: absolute; left: 0; right: 0; top: 0; height: 6px; background: {NAVY_}; }}

.lhead .eb {{ position: relative; font-size: 12px; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: {MUTE_}; margin: 0; }}
.stApp .lhead h1 {{ position: relative; font-size: clamp(28px, 3.4vw, 40px) !important; font-weight: 700 !important; letter-spacing: -.02em;
   line-height: 1.1; margin: 8px 0 8px; padding: 0; color: {NAVY_} !important; }}
.stApp .lhead h1 [data-heading-text] {{ color: {NAVY_} !important; }}
.lhead [data-testid="stHeaderActionElements"] {{ display: none; }}
.stApp .lhead p.sub {{ position: relative; font-size: 16px !important; line-height: 1.6; color: #3D4551; max-width: 82ch; margin: 0; }}
.stApp .lhead p.by {{ position: relative; font-size: 13.5px !important; color: {MUTE_}; margin: 10px 0 0; }}
.lhead p.by b {{ color: {INK_}; }}
.caps {{ position: relative; display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; padding-top: 14px; border-top: 1px solid {RULE}; }}
.cap {{ display: inline-flex; align-items: center; gap: 7px; font-size: 13px; font-weight: 600; color: {INK_}; background: {PAPER};
       border: 1px solid {RULE}; border-radius: 4px; padding: 5px 11px 5px 9px; }}
.cap svg {{ color: {OX}; flex: none; }}
.cap.mode {{ background: {OX_DARK}; border-color: {OX_DARK}; color: #fff; }} .cap.mode svg {{ color: #fff; }}

/* drag-and-drop area */
[data-testid="stFileUploaderDropzone"] {{ display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px;
  text-align: center; min-height: 230px; padding: 28px 20px; border: 2px dashed #A9AEB1; border-radius: 8px; background: {PAPER};
  position: relative; cursor: pointer; transition: border-color .15s, background-color .15s, box-shadow .15s; }}
[data-testid="stFileUploaderDropzone"]::before {{ content: "Drag and drop filings here"; display: block; padding-top: 74px; font-size: 18px;
  font-weight: 700; color: {INK_}; background: url("__DOC__") center top / 64px 64px no-repeat; }}
[data-testid="stFileUploaderDropzone"] > span::before {{ content: "PDF, Excel, Word, CSV or text. Add several at once, or"; display: block;
  font-size: 13.5px; color: {MUTE_}; margin-bottom: 10px; }}
[data-testid="stFileUploaderDropzone"] > span {{ position: static; }}
[data-testid="stFileUploaderDropzone"] > span > button {{ position: static; background: {OX}; border-color: {OX}; color: #fff; border-radius: 10px;
  min-height: 44px; padding: 0 20px; font-weight: 700; border-radius: 4px; }}
[data-testid="stFileUploaderDropzone"] > span > button p, [data-testid="stFileUploaderDropzone"] > span > button [data-testid="stIconMaterial"] {{ color: #fff; }}
[data-testid="stFileUploaderDropzone"] > span > button:hover {{ background: {OX_DARK}; border-color: {OX_DARK}; }}
[data-testid="stFileUploaderDropzone"] > span > button::after {{ content: ""; position: absolute; inset: 0; border-radius: 8px; }}
[data-testid="stFileUploaderDropzoneInstructions"] {{ color: {MUTE_}; font-size: 13px; }}
[data-testid="stFileUploaderDropzone"]:hover, [data-testid="stFileUploaderDropzone"]:focus-within {{
  border-color: {OX}; border-style: solid; background: #E7F2F8; box-shadow: 0 0 0 4px #005EA21F; }}
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChips"]) {{ min-height: 0; padding: 16px; cursor: default; }}
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChips"])::before {{ content: "Drop more filings here, or use + to add";
  padding-top: 0; background: none; font-size: 14px; font-weight: 600; color: {MUTE_}; }}
[data-testid="stFileUploader"] [data-testid="stWidgetLabel"] p {{ font-weight: 700; font-size: 15px; color: {INK_}; }}
/* main box: the panel itself says "Drag and drop filings here", so its label is kept for screen readers only */
[class*="st-key-upload_"] [data-testid="stWidgetLabel"] {{ position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }}
/* the other boxes take orders and question sets, not filings */
[class*="st-key-orders_"] [data-testid="stFileUploaderDropzone"]::before {{ content: "Drag and drop the order or cover letter here"; }}
.st-key-qset [data-testid="stFileUploaderDropzone"]::before {{ content: "Drag and drop a question set (CSV) here"; }}
[class*="st-key-orders_"] [data-testid="stFileUploaderDropzone"] > span::before,
.st-key-qset [data-testid="stFileUploaderDropzone"] > span::before {{ content: "or"; }}
[class*="st-key-orders_"] [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChips"])::before,
.st-key-qset [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChips"])::before {{ content: "Drop another file here to add it"; }}
[class*="st-key-orders_"] [data-testid="stFileUploaderDropzone"], .st-key-qset [data-testid="stFileUploaderDropzone"] {{ min-height: 190px; }}
@media (max-width: 640px) {{ [data-testid="stFileUploaderDropzone"] {{ min-height: 200px; }} .lhead {{ padding: 26px 18px 18px; }}
  .lhead::after {{ display: none; }} }}

/* tabs: large and pinned while scrolling */
[data-testid="stTabs"] [role="tablist"] {{ position: sticky; top: 0; z-index: 20; background: #FFFFFFF2; backdrop-filter: blur(6px);
   border-bottom: 1px solid {RULE}; gap: 2px; padding-top: 6px; margin-top: 10px; }}
[data-testid="stTabs"] [role="tab"] {{ min-height: 50px; padding: 0 13px; }}
[data-testid="stTabs"] [role="tab"] p {{ font-size: 15px; font-weight: 600; color: {MUTE_}; }}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p {{ color: {INK_}; }}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ height: 3px; border-radius: 3px 3px 0 0; }}

/* figures, tables, expanders */
[data-testid="stMain"] [data-testid="stMetric"] {{ background: #fff; border: 1px solid {RULE}; border-top: 3px solid {OX}; border-radius: 6px; padding: 14px 16px 12px; height: 100%; }}
[data-testid="stMain"] [data-testid="stMetricLabel"] p {{ font-weight: 600; color: {MUTE_}; font-size: 13.5px; }}
[data-testid="stMain"] [data-testid="stMetricLabel"], [data-testid="stMain"] [data-testid="stMetricLabel"] div,
[data-testid="stMain"] [data-testid="stMetricLabel"] p {{ white-space: normal; overflow: visible; text-overflow: clip; }}
[data-testid="stMain"] [data-testid="stMetricValue"] {{ font-weight: 700; letter-spacing: -.01em; font-variant-numeric: tabular-nums; color: {INK_}; }}
[data-testid="stElementContainer"]:has(> [data-testid="stMetric"]) {{ height: 100%; }}
[data-testid="stMain"] [data-testid="stDataFrame"] {{ border-radius: 6px; overflow: hidden; }}
[data-testid="stMain"] [data-testid="stExpander"] details {{ border-radius: 6px; border-color: {RULE}; background: #fff; }}
[data-testid="stMain"] [data-testid="stExpander"] summary {{ min-height: 46px; }}
[data-testid="stMain"] [data-testid="stExpander"] summary p {{ font-weight: 600; }}
[data-testid="stChatInput"] > div {{ border-radius: 6px; }}

/* sidebar */
section[data-testid="stSidebar"] > div:first-child {{ background: {PAPER}; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid {RULE}; }}
section[data-testid="stSidebar"] h2 {{ font-size: 18px; font-weight: 800; color: {INK_}; }}
</style>""".replace("__DOC__", DOC_ICON_), unsafe_allow_html=True)


def _ic(path):
    return ("<svg width='15' height='15' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' "
            f"stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'>{path}</svg>")


CAPS = [(_ic("<path d='M14 3v4a1 1 0 0 0 1 1h4'/><path d='M17 21H7a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h7l5 5v11a2 2 0 0 1-2 2z'/>"),
         "Cites the file and page"),
        (_ic("<path d='M9 11l3 3L22 4'/><path d='M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11'/>"), "Automatic arithmetic checks"),
        (_ic("<path d='M12 20h9'/><path d='M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z'/>"), "Drafts information requests"),
        (_ic("<path d='M8 3 4 7l4 4'/><path d='M4 7h16'/><path d='m16 21 4-4-4-4'/><path d='M20 17H4'/>"), "Compares filings")]


def secret(name: str, default=None):
    try:
        return st.secrets.get(name, os.environ.get(name, default))
    except Exception:
        return os.environ.get(name, default)


MAX_Q = int(secret("MAX_QUESTIONS", 25))
MAX_MB = 50
ROOT = Path(__file__).parent
SAMPLES = ROOT / "samples"


def md(text: str) -> str:
    """Show dollar signs literally (Streamlit would otherwise read $...$ as math)."""
    return text.replace("\\$", "$").replace("$", "\\$")


def md_stream(gen):
    for piece in gen:
        yield md(piece)


ss = st.session_state
ss.setdefault("docs", {})          # file hash -> Document
ss.setdefault("chat", [])          # {"role", "content", "sources"}
ss.setdefault("asked", 0)          # AI requests used this session
ss.setdefault("unlocked", not secret("APP_PASSWORD"))
ss.setdefault("upload_key", 0)
ss.setdefault("use_samples", False)
ss.setdefault("use_real", False)
ss.setdefault("orders", {})            # file hash -> Document (orders / cover letters)
ss.setdefault("order_key", 0)
ss.setdefault("use_sample_order", False)
ss.setdefault("compliance", None)      # DataFrame of compliance results
ss.setdefault("figs", {})          # (file hash, model) -> list[Figure]
ss.setdefault("irs", None)         # DataFrame of drafted IRs
ss.setdefault("grades", None)      # DataFrame of graded responses
ss.setdefault("eval", None)        # DataFrame of evaluation results

# ------------------------------------------------------------------ access gate
if not ss.unlocked:
    st.title("DPU Filing Assistant")
    pw = st.text_input("Access code", type="password")
    if pw and pw == secret("APP_PASSWORD"):
        ss.unlocked = True
        st.rerun()
    elif pw:
        st.error("Incorrect access code.")
    st.stop()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    MODELS = dict(llm.MODELS)
    for prov, override in (("groq", secret("GROQ_MODEL")), ("gemini", secret("GEMINI_MODEL"))):
        if override:
            MODELS = {k: (p_, override if p_ == prov else m) for k, (p_, m) in MODELS.items()}
    owner_keys = {p_: secret(P.key_name) for p_, P in llm.PROVIDERS.items()}
    options = list(MODELS) + [llm.NO_AI]
    default = secret("DEFAULT_MODEL")
    if default not in options:
        default = next((lbl for prov in llm.PREFERENCE if owner_keys[prov]
                        for lbl, (p_, _) in MODELS.items() if p_ == prov), llm.NO_AI)
    model_label = st.selectbox("AI model", options, index=options.index(default),
                               help="Free options run on Groq or Google's free tiers. "
                                    "'No AI' keeps search and the arithmetic checks working without any key.")
    if model_label == llm.NO_AI:
        provider, model, P, key, OWNER_KEY = None, "rules", None, None, False
    else:
        provider, model = MODELS[model_label]
        P = llm.PROVIDERS[provider]
        key = owner_keys[provider]
        OWNER_KEY = bool(key)       # the session limit only applies to the app owner's key
        if not key:
            key = st.text_input(f"{P.name} API key", type="password",
                                help=f"{'Free key' if P.free else 'Create one'} at {P.key_url}. "
                                     "It stays in this browser session.")
            if not key:
                st.info(f"No {P.name} key, so the app runs in no-AI mode: search, figures from tables "
                        "and text patterns, checks, template IRs and comparisons still work.")
    AI = bool(key)
    MODE = model if AI else "rules"     # cache key for extracted figures
    counter = st.empty()
    if st.button("Clear documents and results", width="stretch"):
        for k in ("docs", "figs"):
            ss[k] = {}
        ss.chat, ss.use_samples, ss.use_real, ss.irs, ss.grades, ss.eval = [], False, False, None, None, None
        ss.orders, ss.use_sample_order, ss.compliance = {}, False, None
        ss.order_key += 1
        ss.upload_key += 1          # resets the drag-and-drop box
        st.rerun()
    st.divider()
    st.markdown("**Public filings only.** Uploaded files are processed in memory for this session "
                "and are not stored. " + (P.data_note if AI else "In no-AI mode nothing leaves the app.")
                + " Do not upload confidential or redacted material.")
    st.caption("Created by Cathy Kam")

# ------------------------------------------------------------------ upload
_mode = ("No-AI mode: search and checks" if not AI else f"AI: {model_label}")
_MODE_ICON = _ic("<circle cx='12' cy='12' r='9'/><path d='M12 8v4l3 2'/>")
st.markdown(
    "<div class='lhead'><p class='eb'>Regulatory filing review · Public filings only</p><h1>DPU Filing Assistant</h1>"
    "<p class='sub'>Drag in public filings (GAF/PGAF/OGAF, LDAF, rate cases, information-request responses). "
    "Ask questions, pull key figures with automatic checks, draft information requests, "
    "track responses and compare filings. Everything cites the file and page it came from.</p>"
    "<p class='by'>Created by <b>Cathy Kam</b></p><div class='caps'>"
    + "<span class='cap mode'>" + _MODE_ICON + _mode + "</span>"
    + "".join(f"<span class='cap'>{icon}{text}</span>" for icon, text in CAPS) + "</div></div>",
    unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def _read_cache():
    """Files already read, shared by all sessions: (name, content hash) -> (time read, Document)."""
    import collections
    import threading
    return {"items": collections.OrderedDict(), "lock": threading.Lock()}


def read_file(name: str, data: bytes, _progress=None):
    """Read a file once: re-uploads, sample buttons and page refreshes reuse the result (keyed by content).

    Same limits as before (24 files, 3 hours). A plain cache is used instead of st.cache_data because
    st.cache_data replays the progress bar drawn during the first read, and that replay fails ("could not
    be read") whenever the same file is uploaded again in another session or after clearing.
    Each session gets its own copy, as it did with st.cache_data.
    """
    import copy
    import time
    store, key, now = _read_cache(), (name, hashlib.sha1(data).hexdigest()), time.time()
    with store["lock"]:
        for k in [k for k, (t, _) in store["items"].items() if now - t > 3 * 3600]:
            del store["items"][k]
        hit = store["items"].get(key)
        if hit:
            store["items"].move_to_end(key)
            return copy.deepcopy(hit[1])
    doc = ingest.load(name, data, _progress)
    with store["lock"]:
        store["items"][key] = (now, doc)
        while len(store["items"]) > 24:
            store["items"].popitem(last=False)
    return copy.deepcopy(doc)


def load_with_progress(name: str, data: bytes):
    bar = st.progress(0.0, text=f"Reading {name} …")
    try:
        return read_file(name, data, lambda i, n: bar.progress(i / n, text=f"Reading {name}: page {i} of {n}"))
    finally:
        bar.empty()


files = st.file_uploader("Drop filings here", type=[e.lstrip(".") for e in ingest.SUPPORTED],
                         accept_multiple_files=True, key=f"upload_{ss.upload_key}")
current = set()
for f in files or []:
    data = f.getvalue()
    h = hashlib.sha1(data).hexdigest()
    current.add(h)
    if h in ss.docs:
        continue
    if len(data) > MAX_MB * 1e6:
        st.warning(f"{f.name}: larger than {MAX_MB} MB, skipped.")
        continue
    try:
        ss.docs[h] = load_with_progress(f.name, data)
    except Exception as e:
        st.error(f"{f.name}: could not be read ({e}).")

if ss.use_samples or ss.use_real:
    for pth in sorted(SAMPLES.glob("*.*")):
        if pth.suffix not in (".pdf", ".xlsx"):
            continue
        if not ((ss.use_samples and pth.name.startswith("sample_")) or (ss.use_real and pth.name.startswith("real_"))):
            continue
        data = pth.read_bytes()
        h = hashlib.sha1(data).hexdigest()
        current.add(h)
        if h not in ss.docs:
            ss.docs[h] = load_with_progress(pth.name, data)

# files removed from the uploader are dropped from the session
ss.docs = {h: d for h, d in ss.docs.items() if h in current}
docs = list(ss.docs.values())
by_name = {d.name: (h, d) for h, d in ss.docs.items()}

if docs:
    tbl = pd.DataFrame([{
        "File": d.name, "Detected type": d.doc_type,
        "Pages / sheets": d.pages, "Searchable sections": len(d.chunks),
        "IR responses": len({c.ir for c in d.chunks if c.ir}),
        "Dockets": ", ".join(d.dockets[:3]) or "–",
    } for d in docs])
    st.dataframe(tbl, hide_index=True, width="stretch")
    for d in docs:
        if d.warning:
            st.warning(f"**{d.name}:** {d.warning}")
else:
    st.info("Upload one or more filings to start. Supported: PDF, Excel, Word, CSV, text.")
    b1, b2 = st.columns(2)
    if b1.button("Or try it with three fictional sample filings", width="stretch"):
        ss.use_samples = True
        st.rerun()
    if b2.button("Or load a real public filing: NSTAR Gas LDAC, D.P.U. 26-PGAF-NSTAR (corrected)", width="stretch"):
        ss.use_real = True
        st.rerun()

# index lives in this browser session only (never shared between visitors)
key_ = tuple(sorted(ss.docs))
if docs and ss.get("index_key") != key_:
    ss.index = search.Index([c for h in key_ for c in ss.docs[h].chunks])
    ss.index_key = key_
index = ss.get("index") if docs else None


# ------------------------------------------------------------------ helpers
def get_client(cost: int = 1):
    """Return an API client, or show why not and return None."""
    if not AI:
        st.error("Choose a model and add its key in the sidebar.")
        return None
    if OWNER_KEY and ss.asked + cost > MAX_Q:
        st.error(f"Request limit for this session reached ({MAX_Q}). Switch to 'No AI' to keep exploring.")
        return None
    return llm.make_client(provider, key)


def run_ai(fn, cost: int = 1):
    """Run an AI task with friendly errors; counts toward the session limit."""
    client = get_client(cost)
    if client is None:
        return None
    llm.on_wait = lambda secs, name: st.toast(f"Waiting {secs:.0f} s for {name}'s free-tier per-minute limit, "
                                              "then continuing …", icon="⏳")
    try:
        out = fn(client)
    except Exception as e:      # every provider SDK raises its own classes
        st.error(llm.describe_error(e, provider))
        return None
    ss.asked += cost
    return out


def figures_for(names: list[str]) -> list:
    """Extract figures for each named file once per model (or once by rules), reusing results."""
    for n in [n for n in names if (by_name[n][0], MODE) not in ss.figs]:
        h, d = by_name[n]
        # numbered-line schedules are read cell by cell by the parser (exact, no AI);
        # the model, or the no-AI patterns, handle everything else
        sched = verify.schedule_figures(d)
        rest = [c for c in d.chunks if not schedules.parse(c.text)]
        if not AI:
            ss.figs[(h, MODE)] = discovery.dedupe(sched + rules.extract_figures(rest))
            continue
        numeric = [c for c in rest if discovery.has_numbers(c)]
        if not numeric:
            ss.figs[(h, MODE)] = sched
            continue
        cost = max(1, len(discovery._batches(numeric, P.batch_tokens, llm.estimate_tokens)))
        with st.spinner(f"Extracting figures from {n} …"):
            out = run_ai(lambda client: discovery.extract_figures(
                client, model, rest, max_chars=P.batch_tokens, max_tokens=P.tool_tokens, measure=llm.estimate_tokens),
                cost)
        if out is None:
            break
        ss.figs[(h, MODE)] = discovery.dedupe(sched + out)
    return [f for n in names for f in ss.figs.get((by_name[n][0], MODE), [])]


def baseline_budget(p) -> int:
    """Token budget for the whole-document baseline: what fits in one request."""
    return p.request_tokens - p.max_tokens - 800 if p.request_tokens else p.context_tokens * 3


def checks_for(names: list[str], figs: list) -> dict:
    """Formula checks, coverage and issues for the selected filings, computed once per selection."""
    memo = ss.setdefault("_checks", {})
    key = (tuple(names), MODE, len(figs), ss.get("index_key"))
    if key not in memo:
        picked = [by_name[n][1] for n in names]
        fchecks = verify.formula_checks(picked)
        issues = sorted(discovery.run_checks(figs) + verify.formula_issues(fchecks),
                        key=lambda i: {"high": 0, "medium": 1, "low": 2}[i.severity])
        memo.clear()
        memo[key] = {"fchecks": fchecks, "issues": issues, "cov": verify.coverage(picked, figs),
                     "df": discovery.figures_frame(figs)}
    return memo[key]


def all_issues(names: list[str], figs: list) -> list:
    """Figure checks plus schedule formula checks, most severe first."""
    return checks_for(names, figs)["issues"]


def show_number_checks(checks: list):
    if not checks:
        return
    bad = [c for c in checks if c.status != "verified"]
    if not bad:
        st.success(f"✓ All {len(checks)} numbers in this answer appear in the sources it cites "
                   "(and in the named rate class's column, where the source is a schedule).")
        return
    st.warning(f"⚠ {len(bad)} of {len(checks)} numbers in this answer could not be traced to their citation. "
               "Check them against the filing before relying on them:")
    label = {"wrong column": "wrong column", "other source": "not in the cited source", "not found": "not in the filings"}
    st.markdown(md("\n".join(f"- **{c.number}** ({label[c.status]}): {c.detail}" for c in bad)))


def ir_meta() -> "irformat.IRSet":
    return ss.get("ir_meta") or irformat.IRSet()


def add_to_drafts(new: pd.DataFrame) -> int:
    """Append requests to the Draft IRs table, numbered after the existing ones."""
    base = ss.irs if ss.irs is not None else pd.DataFrame(columns=irformat.COLS)
    ss.irs = pd.concat([base, new], ignore_index=True)
    return len(new)


SEV = {"high": "🔴", "medium": "🟠", "low": "⚪"}

tabs = st.tabs([":material/forum: Ask", ":material/calculate: Key figures & checks", ":material/edit_note: Draft IRs",
                ":material/mark_email_read: Track responses", ":material/compare_arrows: Compare filings",
                ":material/fact_check: Compliance", ":material/target: Evaluation"])

# ================================================================== Ask
with tabs[0]:
    scope = st.multiselect("Search within", [d.name for d in docs], default=[d.name for d in docs],
                           help="Limit answers to some of the uploaded files.") if docs else []

    def show_sources(srcs: list, text: str):
        used = answer.cited_ids(text)
        cited = [(n, srcs[n - 1]) for n in used if 0 < n <= len(srcs)]
        if not cited:
            return
        with st.expander(f"Sources cited ({len(cited)})"):
            for n, c in cited:
                st.markdown(f"**[S{n}] {md(c.citation())}**")
                st.text(c.text[:1200] + ("…" if len(c.text) > 1200 else ""))

    for turn in ss.chat:
        with st.chat_message(turn["role"]):
            st.markdown(md(turn["content"]))
            if turn["role"] == "assistant":
                show_number_checks(turn.get("checks", []))
                show_sources(turn.get("sources", []), turn["content"])

    SUGGEST = {
        "GAF / cost of gas filing": ["What peak GAF is proposed for residential heating, and how does it "
                                     "compare with last year?", "What drives the change in the cost of gas?",
                                     "What is the reconciliation over- or under-collection?"],
        "Information request response": ["Summarize each information request and the company's answer.",
                                         "Which responses contain dollar figures, and what are they?"],
        "Rate case": ["What revenue increase is requested and what is the proposed return on equity?",
                      "How does the requested increase affect a typical residential heating bill?"],
    }
    pending = None
    if docs and not ss.chat:
        types = {d.doc_type for d in docs}
        sugg = [q for t in types for q in SUGGEST.get(t, [])][:4] or ["Summarize these filings."]
        for col, q in zip(st.columns(len(sugg)), sugg):
            if col.button(q, width="stretch"):
                pending = q

    question = st.chat_input("Ask about the uploaded filings…", disabled=not docs) or pending
    if question:
        with st.chat_message("user"):
            st.markdown(md(question))
        if AI:
            hits = index.search(question, files=scope or None, max_chars=P.context_tokens, measure=llm.estimate_tokens)
        else:
            hits = sorted(index.search(question, k=3, files=scope or None, always_rank=True),
                          key=lambda h: -h[1])[:3]
        checks = []
        with st.chat_message("assistant"):
            if not hits:
                reply, sources = "I couldn't find anything relevant in the selected files.", []
                st.markdown(reply)
            elif not AI:
                parts = ["No AI model is selected, so here are the most relevant passages. "
                         "Choose a model in the sidebar for a written, cited answer."]
                for n, (c, _) in enumerate(hits, start=1):
                    body = c.text if len(c.text) <= 900 else c.text[:900] + "…"
                    quoted = "\n".join("> " + ln for ln in rules.highlight(body, question).splitlines() if ln.strip())
                    parts.append(f"**{n}. {c.citation()}**\n\n{quoted}")
                reply, sources = "\n\n".join(parts), []
                st.markdown(md(reply))
            else:
                def ask(client):
                    stream, srcs = answer.stream_answer(
                        client, model, question, hits,
                        [{"role": t["role"], "content": t["content"]} for t in ss.chat], P.max_tokens,
                        P.history_turns)
                    return st.write_stream(md_stream(stream)).replace("\\$", "$"), srcs
                out = run_ai(ask)
                if out is None:
                    st.stop()
                reply, sources = out
            checks = verify.check_answer(reply, sources) if sources else []
            show_number_checks(checks)
            show_sources(sources, reply)
        ss.chat += [{"role": "user", "content": question},
                    {"role": "assistant", "content": reply, "sources": sources, "checks": checks}]

    if ss.chat:
        lines = []
        for t in ss.chat:
            lines.append(f"{'Q' if t['role'] == 'user' else 'A'}: {t['content']}\n")
            if t["role"] == "assistant":
                for n in answer.cited_ids(t["content"]):
                    if 0 < n <= len(t.get("sources", [])):
                        lines.append(f"  [S{n}] {t['sources'][n - 1].citation()}\n")
        st.download_button("Download this Q&A", "\n".join(lines).encode(),
                           file_name=f"dpu_filing_qa_{datetime.now():%Y%m%d_%H%M}.txt")

# ================================================================== Key figures
@st.fragment
def _tab_key_figures():
    if AI:
        st.markdown(f"**{model_label}** reads each filing and records every key figure (GAF, LDAF, cost-of-gas "
                    "components, reconciliation, sales, bill impacts) with the exact sentence it came from. "
                    "The app then checks each quote against the page, ties components to totals and flags "
                    "large changes and missing items. The checks are plain arithmetic, not AI.")
    else:
        st.markdown("**No-AI mode:** figures are read from table rows and standard wording "
                    "(\"commodity costs of \\$…\", \"GAF is \\$… per therm\"). This is dependable on tables and "
                    "weaker on free-form prose. The checks are the same arithmetic as with a model.")
    if not docs:
        st.info("Upload filings first.")
    else:
        pick = st.multiselect("Filings", [d.name for d in docs],
                              default=[d.name for d in docs if d.doc_type != "Information request response"]
                              or [d.name for d in docs], key="fig_files")
        done = all((by_name[n][0], MODE) in ss.figs for n in pick)
        if pick and (done or st.button("Extract key figures", type="primary")):
            figs = figures_for(pick)
            if figs:
                ck = checks_for(pick, figs)
                fchecks, issues, cov, df = ck["fchecks"], ck["issues"], ck["cov"], ck["df"]
                n_ok = int(df["verified"].sum())
                n_tie = int((fchecks["Result"] != "✗ does not tie").sum())
                n_cov = int(cov["In figures table"].sum())
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Figures found", len(df))
                c2.metric("Verified against the page", f"{n_ok}/{len(df)}")
                c3.metric("Schedule formulas that tie", f"{n_tie}/{len(fchecks)}" if len(fchecks) else "–")
                c4.metric("Numbers in filing captured", f"{n_cov}/{len(cov)}" if len(cov) else "–")
                c5.metric("Issues flagged", len(issues))

                st.subheader("Checks")
                if not issues:
                    st.success("No issues found: components tie to totals and every figure was verified.")
                for i in issues:
                    where = f" — {i.file}, {', '.join(i.locations)}" if i.locations else (f" — {i.file}" if i.file else "")
                    st.markdown(md(f"{SEV[i.severity]} **{i.kind}** {i.description}{where}"))

                if len(fchecks):
                    with st.expander(f"Schedule formula checks ({n_tie} of {len(fchecks)} tie)",
                                     expanded=n_tie < len(fchecks)):
                        st.caption("Every formula written in a schedule (\"Sum of Line 5 through Line 18\", "
                                   "\"Line 3 + Line 19 + …\") recomputed for every rate class. A difference of "
                                   "one unit in the last decimal place is allowed for rounding of each filed figure.")
                        st.dataframe(fchecks, hide_index=True, width="stretch",
                                     column_config={c: st.column_config.NumberColumn(format="%g")
                                                    for c in ("Filed", "Recomputed", "Difference")})
                missed = cov[~cov["In figures table"]]
                with st.expander(f"Coverage: numbers in the filing not in the figures table ({len(missed)})",
                                 expanded=0 < len(missed) <= 40):
                    st.caption("Every dollar amount, rate, percentage and large number on each page, checked "
                               "against the figures table. Anything listed here was not extracted: review it "
                               "or ask about it. Page, docket, line and year numbers are excluded.")
                    if len(missed):
                        st.dataframe(missed.drop(columns="In figures table"), hide_index=True, width="stretch")
                        st.download_button("Download uncaptured numbers (CSV)", missed.to_csv(index=False).encode(),
                                           file_name="numbers_not_captured.csv")
                    else:
                        st.success("Every number in the selected filings is in the figures table.")

                st.subheader("Figures")
                show = df.assign(metric=df["metric"].map(discovery.METRICS).fillna(df["metric"]),
                                 verified=df["verified"].map({True: "✓", False: "✗ check"}))
                show = show[["file", "metric", "label", "rate_class", "status", "period", "value", "unit",
                             "verified", "location", "quote"]]
                show.columns = ["File", "Metric", "Label", "Rate class", "Status", "Period", "Value", "Unit",
                                "Verified", "Where", "Quote from filing"]
                st.dataframe(show, hide_index=True, width="stretch",
                             column_config={"Value": st.column_config.NumberColumn(format="%g")})
                st.download_button("Download figures (CSV)", show.to_csv(index=False).encode(),
                                   file_name="key_figures.csv")


with tabs[1]:
    _tab_key_figures()

# ================================================================== Draft IRs
@st.fragment
def _tab_draft_irs():
    st.warning("Draft information requests are a starting point for staff review, built from public "
               "filings for demonstration. Edit before use; issuing discovery follows DPU procedure. "
               "Drafts are marked DRAFT and carry no seal or letterhead.")
    if not docs:
        st.info("Upload filings first.")
    else:
        target = st.multiselect("Filings to review", [d.name for d in docs],
                                default=[d.name for d in docs if d.doc_type != "Information request response"]
                                or [d.name for d in docs], key="ir_files")
        tdocs = [by_name[n][1] for n in target]
        first_pages = [verify.page_texts(d)[0][1] if verify.page_texts(d) else "" for d in tdocs]
        st.markdown("**Set details**, as they appear in the title block: *SECOND SET OF INFORMATION "
                    "REQUESTS OF THE DEPARTMENT OF PUBLIC UTILITIES TO … D.P.U. …*")
        c1, c2, c3, c4, c5 = st.columns([2, 1.4, 0.7, 0.8, 1.1])
        company = c1.text_input("Company", irformat.guess_company(first_pages), key="ir_company")
        docket = c2.text_input("Docket (D.P.U. …)", irformat.guess_docket([k for d in tdocs for k in d.dockets],
                                                                         first_pages),
                               key="ir_docket")
        set_no = c3.number_input("Set", 1, 20, 1, key="ir_set")
        prefix = c4.text_input("Label", "DPU", key="ir_prefix",
                               help="Requests are numbered “DPU 1-1”, “DPU 1-2” …; common sets use e.g. “DPU-LDC”.")
        dated = c5.date_input("Dated", key="ir_date")
        refs = {}
        with st.expander("How each filing is cited in the requests (“Refer to …”)"):
            st.caption("Edit to match the filing, e.g. “the Company’s September 17, 2026 Peak GAF filing”.")
            for d in tdocs:
                filed = compliance.filing_date([d])
                refs[d.name] = st.text_input(d.name, irformat.default_reference(
                    d.name, " ".join(t for _, t in verify.page_texts(d)), d.doc_type, filed[0] if filed else None),
                    key=f"ref_{d.name}")
        meta = irformat.IRSet(company.strip() or "the Company", docket.strip(), int(set_no), prefix.strip() or "DPU",
                              irformat.long_date(dated))
        ss.ir_meta, ss.ir_refs = meta, refs
        c1, c2 = st.columns([1, 3])
        n_req = c1.number_input("Requests", 3, 25, 10)
        use_checks = c2.checkbox("Start from the automatic checks (Key figures tab)", value=True,
                                 help="Issues found there (tie-outs, schedule formulas, large changes, missing "
                                      "items) become the first requests.")
        if target and st.button("Draft information requests", type="primary"):
            issues = []
            if use_checks:
                figs = figures_for(target)
                issues = all_issues(target, figs) if figs else []
            chunks_t = [c for n in target for c in by_name[n][1].chunks]
            if AI:
                with st.spinner("Drafting …"):
                    out = run_ai(lambda client: discovery.draft_irs(
                        client, model, chunks_t, issues, meta.prefix, meta.set_no, int(n_req),
                        max_chars=P.batch_tokens, max_tokens=P.max_tokens, measure=llm.estimate_tokens, refs=refs))
            else:
                out = rules.draft_irs(figures_for(target), issues, " ".join(c.text for c in chunks_t),
                                      meta.prefix, meta.set_no, int(n_req), refs=refs,
                                      schedules=[(d.name, loc, sch) for d in tdocs
                                                 for loc, sch in verify.document_schedules(d)],
                                      own_docket=meta.docket)
            if out is not None:
                ss.irs = out
        if ss.get("flash"):
            st.success(ss.flash + " They are at the end of the table below.")
        if not AI:
            st.caption("No-AI mode: requests are templates filled from the automatic checks and the figures "
                       "found (reconcile this total, explain this change, provide workpapers for this "
                       "component). A model writes requests tailored to the filing's content.")
        if ss.irs is not None and len(ss.irs):
            st.caption("Edit directly in the table. Put each subpart on its own line starting “(a)”, “(b)” …; "
                       "quotes, “percent”, sentence spacing and subpart punctuation are applied for you.")
            edited = st.data_editor(ss.irs, hide_index=True, width="stretch", num_rows="dynamic",
                                    key="ir_editor",
                                    column_config={"Request": st.column_config.TextColumn(width="large")})
            edited = irformat.clean(edited, meta)          # blank or added rows, and the format
            problems = [(r["No."], note) for _, r in edited.iterrows() for note in irformat.lint(r["Request"])]
            if problems:
                st.warning(md(f"Format check: {len(problems)} point(s) to fix before issuing:\n" +
                              "\n".join(f"- **{no}** {note}" for no, note in problems)))
            elif len(edited):
                st.success(f"Format check: all {len(edited)} requests cite the document and pinpoint first, make "
                           "a “Please …” request, and use (a), (b) … subparts in the Department's form.")
            with st.expander("Preview", expanded=False):
                st.text(irformat.to_text(edited, meta))
            stem = f"DPU_{meta.docket or 'docket'}_{meta.ordinal.title()}_Set_IRs_DRAFT".replace(" ", "_")
            d1, d2, d3 = st.columns(3)
            vkey = hashlib.sha1((edited.to_json() + repr(meta)).encode()).hexdigest()
            if ss.get("_docx", (None,))[0] != vkey:
                ss._docx = (vkey, irformat.to_docx(edited, meta))
            d1.download_button("Word (.docx), Department format", ss._docx[1], file_name=f"{stem}.docx")
            d2.download_button("Text", irformat.to_text(edited, meta).encode(), file_name=f"{stem}.txt")
            d3.download_button("CSV with rationale and sources", edited.to_csv(index=False).encode(),
                               file_name=f"{stem}.csv")


with tabs[2]:
    _tab_draft_irs()

# ================================================================== Track responses
@st.fragment
def _tab_track_responses():
    st.markdown("Upload the company's responses. Each IR is checked for whether it answers what was asked, "
                "which attachments it relies on (and whether you've uploaded them), and what to follow up on.")
    resp_docs = [d for d in docs if any(c.ir for c in d.chunks)]
    if not resp_docs:
        st.info("No information-request responses detected in the uploaded files.")
    else:
        pick = st.multiselect("Response files", [d.name for d in resp_docs],
                              default=[d.name for d in resp_docs], key="resp_files")
        drafted = list(ss.irs["No."]) if ss.irs is not None and len(ss.irs) else []
        check_drafts = st.checkbox(f"Also flag drafted IRs with no response ({len(drafted)} drafted)",
                                   value=bool(drafted), disabled=not drafted)
        if pick and st.button("Review responses", type="primary"):
            chunks_r = [c for n in pick for c in by_name[n][1].chunks]
            n_ir = len(discovery.ir_groups(chunks_r))
            if AI:
                n_calls = len(discovery.ir_batches(discovery.ir_groups(chunks_r), P.batch_tokens, measure=llm.estimate_tokens))
                with st.spinner(f"Reviewing {n_ir} responses …"):
                    out = run_ai(lambda client: discovery.grade_responses(
                        client, model, chunks_r, [d.name for d in docs], drafted if check_drafts else None,
                        max_chars=P.batch_tokens, max_tokens=P.max_tokens, measure=llm.estimate_tokens), cost=max(1, n_calls))
            else:
                out = rules.grade_responses(chunks_r, [d.name for d in docs], drafted if check_drafts else None)
            if out is not None:
                ss.grades = out
        if not AI:
            st.caption("No-AI mode: responses are checked for objections, deferred answers, attachments "
                       "not uploaded and very short answers. Whether a response fully answers the "
                       "question needs a model (or a person).")
        if ss.grades is not None and len(ss.grades):
            g = ss.grades
            counts = g["Status"].value_counts()
            cols = st.columns(max(1, len(counts)))
            for col, (s, n) in zip(cols, counts.items()):
                col.metric(s.capitalize(), n)
            st.dataframe(g, hide_index=True, width="stretch")
            follow = g[g["Suggested follow-up"].astype(bool)]
            if ss.get("flash"):
                st.success(ss.flash + " Open the Draft IRs tab to edit them.")
            if len(follow) and st.button(f"Add {len(follow)} follow-up requests to the Draft IRs tab"):
                m = ir_meta()
                start = len(ss.irs) + 1 if ss.irs is not None else 1
                new = pd.DataFrame([{
                    "No.": irformat.label(m.prefix, m.set_no, start + i), "Topic": f"Follow-up to {r['IR']}",
                    "Request": irformat.compose(
                        "the Company’s response to information request " + re.sub(r"^([A-Z]+)-", r"\1 ", r["IR"]),
                        str(r["Suggested follow-up"])),
                    "Why": f"{r['Status']}: {r['Gaps']}".strip(": "), "Based on": r["Where"]}
                    for i, (_, r) in enumerate(follow.iterrows())], columns=irformat.COLS)
                ss.flash = f"Added {add_to_drafts(new)} follow-up requests from Track responses."
                st.rerun()
            st.download_button("Download tracker (CSV)", g.to_csv(index=False).encode(),
                               file_name="ir_response_tracker.csv")


with tabs[3]:
    _tab_track_responses()

# ================================================================== Compare
@st.fragment
def _tab_compare():
    st.markdown("Pick last year's filing and this year's. Figures are extracted from both and matched by "
                "metric and rate class, so every change is shown with the page each number came from.")
    names = [d.name for d in docs]
    if len(names) < 2:
        st.info("Upload at least two filings (for example, last year's and this year's GAF filing).")
    else:
        c1, c2 = st.columns(2)
        prior = c1.selectbox("Prior filing", names, index=0)
        cur = c2.selectbox("Current filing", names, index=1)
        if prior == cur:
            st.warning("Choose two different filings.")
        elif st.button("Compare", type="primary") or all((by_name[n][0], MODE) in ss.figs for n in (prior, cur)):
            figs = figures_for([prior, cur])
            if figs:
                cmp = discovery.compare(figs, prior, cur)
                st.dataframe(cmp, hide_index=True, width="stretch", column_config={
                    "value (prior)": st.column_config.NumberColumn("Prior", format="%g"),
                    "value (current)": st.column_config.NumberColumn("Current", format="%g"),
                    "Change": st.column_config.NumberColumn(format="%+g"),
                    "Change %": st.column_config.NumberColumn(format="%+.1f%%")})
                st.download_button("Download comparison (CSV)", cmp.to_csv(index=False).encode(),
                                   file_name="filing_comparison.csv")


with tabs[4]:
    _tab_compare()

# ================================================================== Compliance
@st.fragment
def _tab_compliance():
    st.markdown("Drop in the **Department's order**, a **prior order**, or the filing's **cover letter**. "
                "Each directive, approved value, required schedule or attachment and deadline is pulled out "
                "and checked against the filing above. Values, schedules, attachments and dates are checked by "
                "code: a value that differs from the order, or one over a cap the order sets, is always "
                "flagged as a discrepancy." + (f" **{model_label}** also judges each requirement against the "
                "filing and quotes its evidence." if AI else " In no-AI mode, requirements without a concrete "
                "value or document are marked for review with the most relevant filing passage."))
    oup = st.file_uploader("Department order, prior order or cover letter",
                           type=[e.lstrip(".") for e in ingest.SUPPORTED], accept_multiple_files=True,
                           key=f"orders_{ss.order_key}")
    cur_o = set()
    for f in oup or []:
        data = f.getvalue()
        h = hashlib.sha1(data).hexdigest()
        cur_o.add(h)
        if h not in ss.orders:
            try:
                ss.orders[h] = load_with_progress(f.name, data)
            except Exception as e:
                st.error(f"{f.name}: could not be read ({e}).")
    if ss.use_sample_order:
        for pth in sorted(SAMPLES.glob("order_sample_*.pdf")):
            data = pth.read_bytes()
            h = hashlib.sha1(data).hexdigest()
            cur_o.add(h)
            if h not in ss.orders:
                ss.orders[h] = load_with_progress(pth.name, data)
    ss.orders = {h: d for h, d in ss.orders.items() if h in cur_o}
    order_docs = list(ss.orders.values())
    if not order_docs:
        if st.button("Or use a fictional sample order and cover letter (load the three sample filings above first)"):
            ss.use_sample_order = True
            st.rerun()
    else:
        st.caption("Order documents: " + ", ".join(d.name for d in order_docs))
    if not docs:
        st.info("Upload the filing to check in the box at the top of the page.")
    elif order_docs:
        filing_pick = st.multiselect("Filing to check", [d.name for d in docs], default=[d.name for d in docs],
                                     key="comp_files")
        if filing_pick and st.button("Check the filing against the order", type="primary"):
            filing_docs = [by_name[n][1] for n in filing_pick]
            if AI:
                n_req = len(compliance.extract_requirements(order_docs))
                cost = len(discovery._batches([c for d in order_docs for c in d.chunks], P.batch_tokens,
                                              llm.estimate_tokens)) + max(1, -(-n_req // 3))
                with st.spinner("Reading the order and checking the filing …"):
                    reqs = run_ai(lambda client: compliance.check(
                        order_docs, filing_docs, client, model, index, P.batch_tokens, P.max_tokens,
                        llm.estimate_tokens, filing_pick), cost)
            else:
                reqs = compliance.check(order_docs, filing_docs, index=index)
            if reqs is not None:
                ss.compliance = compliance.results_frame(reqs, index, filing_pick)
        if ss.compliance is not None and len(ss.compliance):
            cdf = ss.compliance
            st_ = cdf["Status"]
            disc = cdf[st_ == "✗ Discrepancy"]
            gaps = cdf[st_.isin(["✗ Not met", "✗ Not provided", "? Not found"])]
            part = cdf[st_.isin(["◐ Partly met", "? Review"])]
            ok = cdf[st_.str.startswith("✓")]
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Requirements", len(cdf))
            m2.metric("✗ Discrepancies", len(disc))
            m3.metric("✗ Not met / missing", len(gaps))
            m4.metric("◐ Partly met / review", len(part))
            m5.metric("✓ Met / found", len(ok))
            if len(disc):
                st.subheader("Discrepancies")
                for _, r in disc.iterrows():
                    st.error(md(f"**{r['ID']}** · {r['Requirement']}\n\n**What differs:** "
                                f"{r['Discrepancy / what to check']}\n\n*Order: {r['From']}*"))
            if len(gaps):
                st.subheader("Not met or missing")
                for _, r in gaps.iterrows():
                    st.warning(md(f"**{r['ID']}** · {r['Status']} · {r['Requirement']}\n\n"
                                  f"{r['Discrepancy / what to check']}\n\n*Order: {r['From']}*"))
            if len(part):
                st.subheader("Partly met or needs review")
                for _, r in part.iterrows():
                    ev = f"\n\nClosest filing passage ({r['Where in filing']}): {r['Filing evidence'][:250]}" \
                        if r["Filing evidence"] else ""
                    st.info(md(f"**{r['ID']}** · {r['Status']} · {r['Requirement']}\n\n"
                               f"{r['Discrepancy / what to check']}{ev}\n\n*Order: {r['From']}*"))
            with st.expander(f"All requirements ({len(cdf)})", expanded=not (len(disc) or len(gaps))):
                st.dataframe(cdf, hide_index=True, width="stretch")
            c1, c2 = st.columns(2)
            c1.download_button("Download compliance table (CSV)", cdf.to_csv(index=False).encode(),
                               file_name="compliance_check.csv")
            if ss.get("flash"):
                c2.success(ss.flash + " Open the Draft IRs tab to edit them.")
            if c2.button("Add follow-up IRs for every gap to the Draft IRs tab"):
                m = ir_meta()
                refs = {d.name: compliance.order_reference(d) for d in order_docs}
                filing_ref = next(iter((ss.get("ir_refs") or {}).values()), "the Company’s filing")
                new = compliance.follow_up_irs(cdf, m.prefix, m.set_no,
                                               (len(ss.irs) if ss.irs is not None else 0) + 1, refs, filing_ref)
                ss.flash = f"Added {add_to_drafts(new)} follow-up requests from the compliance check."
                st.rerun()


with tabs[5]:
    _tab_compliance()

# ================================================================== Evaluation
@st.fragment
def _tab_evaluation():
    st.markdown("How often is the assistant right? Load a question set with known answers "
                "(a CSV: `id, question, files, expected_values, expected_location`), then score "
                "retrieval (free) or full answers and citations, optionally against a whole-document "
                "baseline, which is what pasting the filings into a chat app would give.")
    sample_q = ROOT / "eval" / "questions_sample.csv"
    up = st.file_uploader("Question set (CSV)", type=["csv"], key="qset")
    try:
        qs = evaluate.load_questions(up.getvalue() if up else sample_q)
    except Exception as e:
        qs = []
        st.error(f"Could not read the question set: {e}")
    if not up:
        st.caption(f"Using the sample set ({len(qs)} questions on the fictional sample filings). "
                   "Load the samples above to run it.")
    have = {d.name for d in docs}
    runnable = [q for q in qs if set(q.files) <= have]
    st.write(f"{len(runnable)} of {len(qs)} questions have all their files uploaded.")
    c1, c2, c3 = st.columns(3)
    k = c1.number_input("Passages per question (k)", 2, 30, 8)
    base = c2.checkbox("Include whole-document baseline", value=True)
    if AI and P.free:
        st.caption(f"{P.name}'s free tier has a per-minute token limit, so scoring runs slowly and the "
                   f"the baseline can only include about {baseline_budget(P):,} tokens of each filing, so on "
                   "long filings it is not a fair comparison. Use Gemini or Claude for the baseline.")
    st.download_button("Template for scoring ChatGPT / Claude.ai by hand",
                       evaluate.manual_template(qs).encode(), file_name="manual_comparison.csv")
    if runnable:
        b1, b2 = st.columns(2)
        all_chunks = [c for d in docs for c in d.chunks]
        if b1.button("Score retrieval (free)"):
            ss.eval = evaluate.results_frame(evaluate.run(runnable, all_chunks, k=int(k)))
        cost = len(runnable) * (2 if base else 1)
        if b2.button(f"Score answers ({cost} API requests)", type="primary", disabled=not AI,
                     help="Needs a model. Uses your own API key; on the shared demo key this may exceed "
                          "the session limit."):
            bar = st.progress(0.0)
            res = run_ai(lambda client: evaluate.run(
                runnable, all_chunks, client=client, model=model, k=int(k), baseline=base,
                max_chars=P.context_tokens, max_tokens=P.max_tokens, measure=llm.estimate_tokens,
                baseline_chars=baseline_budget(P),
                progress=lambda i, n, q: bar.progress(i / n, text=f"{q.id}: {q.question[:60]}")), cost)
            if res is not None:
                ss.eval = evaluate.results_frame(res)
    if ss.eval is not None:
        st.dataframe(evaluate.summary(ss.eval), hide_index=True)
        st.dataframe(ss.eval, hide_index=True, width="stretch")
        st.download_button("Download report (Markdown)",
                           evaluate.report_markdown(ss.eval, "Evaluation", f"Model {model_label}, k={k}").encode(),
                           file_name="evaluation_report.md")
        st.download_button("Download results (CSV)", ss.eval.to_csv(index=False).encode(),
                           file_name="evaluation_results.csv")


with tabs[6]:
    _tab_evaluation()

counter.caption(f"AI requests this session: {ss.asked}" + (f" / {MAX_Q}" if OWNER_KEY else ""))

ss.pop("flash", None)        # shown once, on the full rerun after the action
