import os
import io
import csv
import sqlite3
import hashlib
import re
import uuid
import asyncio
from datetime import datetime, date, time, timedelta
from pathlib import Path

import requests
import streamlit as st
from groq import Groq
from gtts import gTTS
import edge_tts
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# MediTrack — anonymous medicine organizer
# ============================================================
st.set_page_config(page_title="MediTrack", page_icon="✚", layout="wide")
DB_PATH = Path(os.getenv("MEDTRACK_DB_PATH", "meditrack.db"))
CHAT_MODEL = "openai/gpt-oss-120b"
WHISPER_MODEL = "whisper-large-v3"

st.markdown("""
<style>
:root { color-scheme: light dark; }
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: var(--background-color); color: var(--text-color); }
.block-container { padding-top: 1.4rem; padding-bottom: 2.8rem; max-width: 1450px; }
h1, h2, h3, h4, p, label, .stMarkdown { color: var(--text-color); }
h1, h2, h3, h4 { font-family: 'Manrope', sans-serif; font-weight: 750; }
[data-testid="stSidebar"] { background: var(--secondary-background-color); border-right: 1px solid rgba(128,128,128,.22); }
[data-testid="stSidebar"] * { color: var(--text-color); }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .58rem .72rem; border-radius: 10px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: rgba(128,128,128,.14); }
.hero { background: linear-gradient(115deg, #14263D 0%, #214968 62%, #168F91 100%); border-radius: 22px; padding: 30px 32px; color: white; margin-bottom: 22px; box-shadow: 0 12px 28px rgba(20,38,61,.12); }
.hero .kicker { color: #A9F0E8; font-size: .72rem; font-weight: 800; letter-spacing: 1.8px; text-transform: uppercase; margin-bottom: 9px; }
.hero-title { color: white !important; font-family: 'Manrope', sans-serif; font-size: 2.15rem; font-weight: 800; letter-spacing: -1px; margin: 0; }
.hero-sub { color: #F0F7FA !important; margin: 7px 0 0; font-size: 1rem; max-width: 760px; }
.metric, div[data-testid="stMetric"] { background: var(--secondary-background-color); color: var(--text-color); border: 1px solid rgba(128,128,128,.25); padding: 17px 19px; border-radius: 17px; box-shadow: 0 5px 18px rgba(22,43,65,.035); }
.metric-label, div[data-testid="stMetric"] label { color: var(--text-color) !important; opacity: .72; font-size: .82rem; font-weight: 700; }
.metric-value, div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: var(--text-color) !important; font-family: 'Manrope', sans-serif; font-size: 1.75rem; font-weight: 800; }
.metric-note { color: var(--text-color); opacity: .7; font-size: 12px; }
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button { border-radius: 11px; border: 0; font-weight: 700; min-height: 2.65rem; background: var(--primary-color); color: white; }
.stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover { filter: brightness(.92); color: white; }
.stButton > button:focus, .stFormSubmitButton > button:focus { box-shadow: 0 0 0 .2rem rgba(22,166,161,.25); }
div[data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] { background: var(--secondary-background-color); color: var(--text-color); border: 1px solid rgba(128,128,128,.25) !important; padding: 18px; border-radius: 17px !important; box-shadow: 0 5px 18px rgba(22,43,65,.025); }
input, textarea, [data-baseweb="select"] > div { border-radius: 10px !important; }
input, textarea { color: var(--text-color) !important; }
div[data-testid="stDataFrame"], div[data-testid="stTable"] { border-radius: 14px; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { border-radius: 10px; padding: 8px 14px; }
.stAlert { border-radius: 12px; }
.pill { display: inline-block; background: rgba(22,166,161,.15); color: var(--text-color) !important; border: 1px solid rgba(22,166,161,.3); border-radius: 999px; padding: 5px 10px; font-size: 11px; font-weight: 800; margin: 2px 2px 2px 0; }
hr { border-color: rgba(128,128,128,.28); }
footer { visibility: hidden; }
@media (max-width: 700px) { .block-container { padding-left: 1rem; padding-right: 1rem; } .hero { padding: 23px 20px; border-radius: 17px; } .hero-title { font-size: 1.8rem; } }
</style>
""", unsafe_allow_html=True)

# --------------------------- DATABASE ---------------------------
def db():
    # Separate database file for each anonymous active browser session.
    guest_id = st.session_state.get("guest_id", "guest")
    suffix = hashlib.sha256(guest_id.encode()).hexdigest()[:20]
    user_db = DB_PATH.with_name(f"{DB_PATH.stem}_{suffix}{DB_PATH.suffix}")
    user_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(user_db, check_same_thread=False, timeout=20)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 20000")
    return conn


def init_db():
    with db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS medicines(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL, ingredient TEXT DEFAULT '', strength TEXT DEFAULT '',
            form TEXT DEFAULT '', barcode TEXT DEFAULT '', quantity INTEGER DEFAULT 0,
            low_stock INTEGER DEFAULT 0, expiry TEXT DEFAULT '', schedule TEXT DEFAULT '',
            notes TEXT DEFAULT '', created_at TEXT NOT NULL, image BLOB)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS reminders(
            id INTEGER PRIMARY KEY AUTOINCREMENT, medicine_id INTEGER,
            title TEXT NOT NULL, remind_date TEXT NOT NULL, remind_time TEXT NOT NULL,
            repeat_rule TEXT DEFAULT 'Once', completed INTEGER DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY(medicine_id) REFERENCES medicines(id) ON DELETE SET NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS activity(
            id INTEGER PRIMARY KEY AUTOINCREMENT, category TEXT NOT NULL,
            details TEXT NOT NULL, created_at TEXT NOT NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS dose_events(
            id INTEGER PRIMARY KEY AUTOINCREMENT, reminder_id INTEGER,
            medicine_id INTEGER, medicine_name TEXT NOT NULL,
            scheduled_for TEXT NOT NULL, status TEXT NOT NULL,
            recorded_at TEXT NOT NULL,
            UNIQUE(reminder_id, scheduled_for))""")
        columns = {r[1] for r in conn.execute("PRAGMA table_info(medicines)")}
        if "image" not in columns:
            conn.execute("ALTER TABLE medicines ADD COLUMN image BLOB")
        conn.commit()


def log_event(category, details):
    with db() as conn:
        conn.execute("INSERT INTO activity(category,details,created_at) VALUES(?,?,?)",
                     (category, str(details)[:500], datetime.now().isoformat(timespec="minutes")))


def medicines_all():
    with db() as conn:
        return conn.execute("""SELECT id,name,ingredient,strength,form,barcode,quantity,
            low_stock,expiry,schedule,notes,image FROM medicines ORDER BY name COLLATE NOCASE""").fetchall()


def medicine_by_id(mid):
    with db() as conn:
        return conn.execute("SELECT id,name,ingredient,strength,form,barcode,quantity,low_stock,expiry,schedule,notes,image FROM medicines WHERE id=?", (mid,)).fetchone()


def save_medicine(data, med_id=None):
    with db() as conn:
        if med_id:
            conn.execute("""UPDATE medicines SET name=?,ingredient=?,strength=?,form=?,barcode=?,
                quantity=?,low_stock=?,expiry=?,schedule=?,notes=?,image=? WHERE id=?""", (*data, med_id))
        else:
            conn.execute("""INSERT INTO medicines(name,ingredient,strength,form,barcode,quantity,
                low_stock,expiry,schedule,notes,image,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (*data, datetime.now().isoformat(timespec="minutes")))
    log_event("Medicine saved", data[0])


def remove_medicine(mid, name):
    with db() as conn:
        conn.execute("DELETE FROM reminders WHERE medicine_id=?", (mid,))
        conn.execute("DELETE FROM dose_events WHERE medicine_id=?", (mid,))
        conn.execute("DELETE FROM medicines WHERE id=?", (mid,))
    log_event("Medicine removed", name)


def reminders_all():
    with db() as conn:
        return conn.execute("""SELECT r.id,r.medicine_id,r.title,r.remind_date,r.remind_time,
            r.repeat_rule,r.completed,m.name FROM reminders r LEFT JOIN medicines m ON m.id=r.medicine_id
            ORDER BY r.remind_date,r.remind_time""").fetchall()


def add_reminder(mid, title, d, t, repeat):
    with db() as conn:
        conn.execute("INSERT INTO reminders(medicine_id,title,remind_date,remind_time,repeat_rule,created_at) VALUES(?,?,?,?,?,?)",
                     (mid, title, str(d), t.strftime("%H:%M"), repeat, datetime.now().isoformat(timespec="minutes")))
    log_event("Reminder created", f"{title} — {d} {t}")


def delete_reminder(rid):
    with db() as conn:
        conn.execute("DELETE FROM reminders WHERE id=?", (rid,))
        conn.execute("DELETE FROM dose_events WHERE reminder_id=?", (rid,))
    log_event("Reminder deleted", f"Reminder #{rid}")


def event_for(rid, scheduled_for):
    with db() as conn:
        return conn.execute("SELECT status FROM dose_events WHERE reminder_id=? AND scheduled_for=?", (rid, scheduled_for)).fetchone()


def record_dose(reminder, scheduled_for, status):
    rid, mid, title, _, _, _, _, medname = reminder
    with db() as conn:
        conn.execute("""INSERT INTO dose_events(reminder_id,medicine_id,medicine_name,scheduled_for,status,recorded_at)
            VALUES(?,?,?,?,?,?) ON CONFLICT(reminder_id,scheduled_for) DO UPDATE SET
            status=excluded.status, recorded_at=excluded.recorded_at""",
            (rid, mid, medname or title, scheduled_for, status, datetime.now().isoformat(timespec="minutes")))
    log_event(f"Dose {status.lower()}", f"{medname or title} — {scheduled_for}")


def dose_history():
    with db() as conn:
        return conn.execute("SELECT medicine_name,scheduled_for,status,recorded_at FROM dose_events ORDER BY scheduled_for DESC LIMIT 500").fetchall()


def activity_all():
    with db() as conn:
        return conn.execute("SELECT category,details,created_at FROM activity ORDER BY id DESC LIMIT 200").fetchall()


# Keep a stable anonymous visitor ID in the browser URL query parameters.
# This avoids a third-party browser-storage component that can fail while
# parsing its response. Do not share a URL containing the guest parameter.
if "guest_id" not in st.session_state:
    try:
        saved_guest_id = st.query_params.get("guest", "")
    except Exception:
        saved_guest_id = ""

    if isinstance(saved_guest_id, str) and re.fullmatch(r"[a-f0-9]{32}", saved_guest_id):
        st.session_state.guest_id = saved_guest_id
    else:
        st.session_state.guest_id = uuid.uuid4().hex
        try:
            st.query_params["guest"] = st.session_state.guest_id
        except Exception:
            # The current session still works even if query parameters are unavailable.
            pass

init_db()

# --------------------------- API / SECRETS ---------------------------
def secret_value(key, default=""):
    try:
        return st.secrets.get(key, default)
    except Exception:
        return os.getenv(key, default)


def groq_client():
    key = secret_value("GROQ_API_KEY")
    return Groq(api_key=key) if key else None



SAFETY_PROMPT = """You are MediTrack, a medicine-information assistant. Answer only questions about medicines, medicine labels, safe storage, package information, and using this app. If asked about unrelated topics, politely say you can only help with medicine-related information. Give general educational information only. Do not diagnose, prescribe, recommend starting/stopping a medicine,
or create/change a personal dose or treatment schedule. Never calculate an individual
dose. Do not identify loose tablets by appearance. Do not claim a fact is verified unless
a trustworthy source is supplied. Explain uncertainty and encourage checking the official
package leaflet and asking a pharmacist or qualified clinician. For urgent or worrying
symptoms, advise contacting a qualified healthcare professional or local emergency service.
Keep answers short and direct, normally 3-6 bullet points or a brief paragraph. Start with the main answer. Mention common purpose and important warnings only when relevant. Never guess missing facts or give individual dosing instructions."""


def chat_answer(question, lang, prior=None):
    """Medicine-only chat using the Groq API; no Hugging Face account is needed."""
    client = groq_client()
    if not client:
        raise RuntimeError("GROQ_API_KEY is missing. Add it in Streamlit Secrets to use the AI assistant.")
    messages = [{"role": "system", "content": SAFETY_PROMPT + f" Reply in {lang}."}]
    if prior:
        messages.extend(prior[-8:])
    messages.append({"role": "user", "content": question})
    try:
        result = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            temperature=0.25,
            max_completion_tokens=450,
        )
        answer = result.choices[0].message.content
        if not answer or not str(answer).strip():
            raise RuntimeError("The AI returned an empty answer. Please try again.")
        return str(answer).strip()
    except Exception as exc:
        raise RuntimeError(
            "Groq could not answer. Check your API key, model access and free-tier limits. "
            f"Provider message: {exc}"
        ) from exc


def speech_to_text(audio, lang):
    client = groq_client()
    if not client:
        raise RuntimeError("GROQ_API_KEY is missing from Streamlit Secrets.")
    mime = getattr(audio, "type", "") or "audio/wav"
    ext = "webm" if "webm" in mime else "mp4" if "mp4" in mime else "wav"
    result = client.audio.transcriptions.create(file=(f"question.{ext}", audio.getvalue()),
        model=WHISPER_MODEL, response_format="json", language="ur" if lang == "Urdu" else "en")
    return result.text


def clean_for_speech(text):
    """Remove Markdown decoration without removing spoken words or numbers."""
    text = str(text or "")
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"!\[([^]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[*_#>|~]+", " ", text)
    text = re.sub(r"[\[\]{}()]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def speak(text, lang):
    cleaned = clean_for_speech(text)[:3500]
    # Pakistani neural voices where the speech service is available.
    voice = "ur-PK-UzmaNeural" if lang == "Urdu" else "en-PK-AsadNeural"

    async def create_pakistani_voice():
        communicator = edge_tts.Communicate(cleaned, voice)
        parts = []
        async for chunk in communicator.stream():
            if chunk["type"] == "audio":
                parts.append(chunk["data"])
        return b"".join(parts)

    try:
        audio_data = asyncio.run(create_pakistani_voice())
        if audio_data:
            return audio_data
    except Exception:
        pass
    # Fallback if the neural voice service is unavailable.
    audio = io.BytesIO()
    gTTS(text=cleaned, lang="ur" if lang == "Urdu" else "en", slow=False).write_to_fp(audio)
    return audio.getvalue()


def occurrences(reminder, start_day=None, end_day=None):
    """Return scheduled occurrences for a reminder over a bounded date window."""
    rid, mid, title, start_text, time_text, repeat, completed, medname = reminder
    start = date.fromisoformat(start_text)
    first = start_day or max(start, date.today() - timedelta(days=30))
    last = end_day or (date.today() + timedelta(days=7))
    day = max(start, first)
    out = []
    while day <= last:
        include = (repeat == "Daily" or (repeat == "Weekly" and day.weekday() == start.weekday()) or
                   (repeat == "Once" and day == start))
        if include:
            scheduled = f"{day.isoformat()} {time_text}"
            out.append((reminder, scheduled))
        if repeat == "Once" and day >= start:
            break
        day += timedelta(days=1)
    return out


# --------------------------- SESSION STATE ---------------------------
for key, default in {"messages": [], "last_answer": "", "voice_text": ""}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def clear_voice_input():
    """Clear only the recognised voice text, leaving the conversation intact."""
    st.session_state.voice_text = ""


def clear_conversation():
    """Clear chat history without changing the voice widget's state."""
    st.session_state.messages = []
    st.session_state.last_answer = ""

# --------------------------- SIDEBAR ---------------------------
with st.sidebar:
    st.markdown("""
    <div style="padding:12px 5px 22px 5px;">
      <div style="font-size:29px;font-weight:800;letter-spacing:-.8px;color:#F4F8FC;">
        <span style="color:#70E0D5;">✚</span> MediTrack
      </div>
      <div style="font-size:11px;color:#B9C8D8;letter-spacing:1.6px;margin-top:4px;">
        SMART MEDICINE MANAGEMENT
      </div>
    </div>
    <div style="font-size:11px;color:#9FB4C8;font-weight:800;letter-spacing:1.4px;margin:8px 0;">
      WORKSPACE
    </div>
    """, unsafe_allow_html=True)
    page = st.radio("MENU", ["📊 Dashboard", "💊 My Medicines", "⏰ Reminders", "🗓️ Intake History",
        "🤖 AI Assistant", "📋 Medicine Reports", "🕘 Activity History", "⚙️ Settings & About"])
    page = page.split(" ", 1)[1]
    st.markdown("---")
    st.markdown("""
    <div style="background:rgba(255,255,255,.09);padding:14px;border-radius:13px;">
      <div style="font-size:12px;font-weight:800;color:#A9F0E8;">YOUR HEALTH, ORGANIZED</div>
      <div style="font-size:11px;color:#D0DCE7;line-height:1.5;margin-top:6px;">
        Keep medicine details, reminders and intake history organized in one place.
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div style="margin-top:12px;"><span class="pill">AI chat</span> <span class="pill">Voice</span> <span class="pill">Medicine pictures</span></div>', unsafe_allow_html=True)
    st.caption("Your workspace is linked to this browser. Use the same browser to return to your saved demo data.")

st.markdown("""
<div class="hero"><div class="kicker">Your personal medicine organiser</div>
<div class="hero-title">MediTrack</div>
<div class="hero-sub">A simple, AI-assisted space to organise your medicine list, review reminders and understand medicine information.</div></div>
""", unsafe_allow_html=True)
meds = medicines_all()
reminders = reminders_all()
today = date.today()

# --------------------------- DASHBOARD ---------------------------
if page == "Dashboard":
    st.subheader("Your overview")
    todays = []
    for rem in reminders:
        todays.extend([(rem, when) for r, when in occurrences(rem, today, today)])
    pending = [x for x in todays if not event_for(x[0][0], x[1]) and datetime.strptime(x[1], "%Y-%m-%d %H:%M") >= datetime.now()]
    expired = [m for m in meds if m[8] and m[8] < today.isoformat()]
    expiring = [m for m in meds if m[8] and today.isoformat() <= m[8] <= (today + timedelta(days=30)).isoformat()]
    low = [m for m in meds if m[6] <= m[7] and m[7] > 0]
    cols = st.columns(4)
    for col, label, value, note in [(cols[0], "Medicines", len(meds), "Saved entries"),
        (cols[1], "Today's doses", len(todays), "Scheduled today"), (cols[2], "Pending doses", len(pending), "Not yet recorded"),
        (cols[3], "Medicine alerts", len(expired)+len(expiring)+len(low), "Stock or expiry")]:
        with col:
            st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("### Today's schedule")
        if not todays: st.info("No doses scheduled for today. Add a reminder to begin.")
        for rem, scheduled in todays:
            status = event_for(rem[0], scheduled)
            st.write(f"**{scheduled[-5:]} — {rem[7] or rem[2]}**")
            st.caption(status[0] if status else ("Upcoming" if datetime.strptime(scheduled, "%Y-%m-%d %H:%M") >= datetime.now() else "Past reminder — check Intake History"))
    with right:
        st.markdown("### Medicine alerts")
        for m in expired: st.error(f"{m[1]} — expiry date passed ({m[8]}). Do not use; ask a pharmacist about safe disposal.")
        for m in expiring: st.warning(f"{m[1]} — expiry date: {m[8]}")
        for m in low: st.info(f"{m[1]} — quantity {m[6]} (low-stock threshold {m[7]})")
        if not (expired or expiring or low): st.success("No stock or expiry alerts based on the details entered.")

    st.markdown("### Your medicine routine")
    if meds:
        med_choices = {m[1]: m[0] for m in meds}
        selected_names = st.multiselect("Show saved medicines", list(med_choices), default=list(med_choices))
        selected_ids = {med_choices[name] for name in selected_names}
        stock_rows = [{"Medicine": m[1], "Quantity": int(m[6] or 0)} for m in meds if m[0] in selected_ids]
        if stock_rows:
            fig = px.bar(stock_rows, x="Medicine", y="Quantity", color="Medicine", title="Saved medicine quantities", hover_data={"Medicine": True, "Quantity": True})
            fig.update_layout(showlegend=False, height=340, clickmode="event+select")
            fig.update_layout(template="plotly_dark" if st.get_option("theme.base") == "dark" else "plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#F3F6FA" if st.get_option("theme.base") == "dark" else "#243447")
            st.plotly_chart(fig, use_container_width=True, key="dashboard_stock_chart")
        else:
            st.info("Select at least one saved medicine to view its chart.")
        linked_events = [e for e in dose_history() if any(m[1] == e[0] and m[0] in selected_ids for m in meds)]
        if linked_events:
            status_counts = {"Taken": 0, "Skipped": 0, "Missed": 0}
            for _, _, status, _ in linked_events:
                if status in status_counts: status_counts[status] += 1
            fig = px.pie([{"Status": key, "Count": value} for key, value in status_counts.items()], names="Status", values="Count", hole=0.52, title="Intake status for selected medicines")
            fig.update_layout(height=340)
            fig.update_layout(template="plotly_dark" if st.get_option("theme.base") == "dark" else "plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#F3F6FA" if st.get_option("theme.base") == "dark" else "#243447")
            st.plotly_chart(fig, use_container_width=True, key="dashboard_intake_chart")
        else:
            st.caption("Intake graphs will update as you record doses for the selected medicines.")
    else:
        st.info("Save a medicine to create a personal routine chart. Graphs use your saved records, not sample data.")

    st.markdown("### Recent intake summary")
    recent_events = dose_history()
    if recent_events:
        st.caption("The summary above is calculated from your saved medicine and intake records.")
    else:
        st.caption("Your intake summary will appear after you record dose events.")

    st.caption("In-app reminders appear while MediTrack is open. This app does not send background phone notifications or SMS.")

# --------------------------- MEDICINES ---------------------------
elif page == "My Medicines":
    st.subheader("Medicine inventory")
    st.caption("Enter details exactly as printed on the package or provided by your healthcare professional.")
    mode = st.radio("Action", ["Add a medicine", "Edit an existing medicine"], horizontal=True)
    selected = None
    if mode == "Edit an existing medicine":
        if not meds:
            st.info("Add a medicine first.")
        else:
            labels = {f"{m[1]} — {m[3] or 'strength not entered'} (ID {m[0]})": m[0] for m in meds}
            choice = st.selectbox("Choose medicine to edit", list(labels))
            selected = medicine_by_id(labels[choice])
    if mode == "Add a medicine" or selected:
        m = selected
        with st.form("medicine_form_" + (str(m[0]) if m else "new"), clear_on_submit=(m is None)):
            c1, c2 = st.columns(2)
            name = c1.text_input("Medicine / product name *", value=m[1] if m else "")
            ingredient = c2.text_input("Active ingredient (if known)", value=m[2] if m else "")
            strength = c1.text_input("Strength as printed", value=m[3] if m else "")
            form = c2.selectbox("Dosage form", ["Not specified","Tablet","Capsule","Syrup","Drops","Cream / ointment","Injection","Inhaler","Other"], index=(["Not specified","Tablet","Capsule","Syrup","Drops","Cream / ointment","Injection","Inhaler","Other"].index(m[4]) if m and m[4] in ["Not specified","Tablet","Capsule","Syrup","Drops","Cream / ointment","Injection","Inhaler","Other"] else 0))
            barcode = m[5] if m else ""
            quantity = c2.number_input("Quantity recorded", min_value=0, max_value=100000, value=int(m[6]) if m else 0)
            low_stock = c1.number_input("Low-stock threshold", min_value=0, max_value=100000, value=int(m[7]) if m else 5)
            expiry_default = date.fromisoformat(m[8]) if m and m[8] else None
            expiry = c2.date_input("Expiry date (optional)", value=expiry_default)
            schedule = st.text_input("Schedule note (optional)", value=m[9] if m else "", placeholder="Use the schedule prescribed by your healthcare professional")
            notes = st.text_area("Notes (optional)", value=m[10] if m else "")
            package = st.file_uploader("Medicine package picture (optional)", type=["png","jpg","jpeg","webp"], key="medicine_image_" + (str(m[0]) if m else "new"))
            if m and m[11]: st.image(m[11], caption="Currently saved package picture", width=180)
            save = st.form_submit_button("Update medicine" if m else "Save medicine", use_container_width=True)
            if save:
                if not name.strip(): st.error("Enter the medicine name.")
                elif len(name.strip()) > 100 or len(ingredient) > 120: st.error("Please shorten the medicine name or ingredient.")
                else:
                    img = package.getvalue() if package else (m[11] if m else None)
                    data = (name.strip(), ingredient.strip(), strength.strip(), form, barcode.strip(), int(quantity), int(low_stock),
                        expiry.isoformat() if expiry else "", schedule.strip(), notes.strip(), img)
                    save_medicine(data, m[0] if m else None)
                    st.success("Medicine updated." if m else "Medicine saved.")
                    st.rerun()
    st.markdown("---")
    st.markdown("### Saved medicines")
    if not meds: st.info("Your medicine list is empty.")
    for m in meds:
        with st.container(border=True):
            photo_col, details_col, icon_col = st.columns([1.15, 4.2, 0.55], vertical_alignment="center")
            with photo_col:
                if m[11]:
                    st.image(m[11], use_container_width=True, caption="Your photo")
                else:
                    st.markdown("<div style='min-height:92px;display:flex;align-items:center;justify-content:center;border:1px dashed rgba(128,128,128,.45);border-radius:12px;font-size:12px;opacity:.75;'>No photo</div>", unsafe_allow_html=True)
            with details_col:
                st.markdown(f"**{m[1]}**")
                st.caption(" · ".join(v for v in [m[2], m[3], m[4]] if v) or "No additional details")
                st.write(f"Quantity: **{m[6]}** · Low-stock threshold: {m[7]} · Expiry: {m[8] or 'Not entered'}")
                if m[9]: st.caption(f"Schedule note: {m[9]}")
                if m[10]: st.write(m[10])
                if st.button("Delete medicine", key=f"delmed{m[0]}"):
                    remove_medicine(m[0], m[1]); st.rerun()
            with icon_col:
                # Display an icon that matches the saved medicine dosage form.
                form_icons = {
                    "Not specified": "🩺",
                    "Tablet": "💊",
                    "Capsule": "💊",
                    "Syrup": "🧴",
                    "Drops": "💧",
                    "Cream / ointment": "🧴",
                    "Injection": "💉",
                    "Inhaler": "🌬️",
                    "Other": "🧪",
                }
                medicine_icon = form_icons.get(m[4], "💊")
                st.markdown(
                    f"<div style='font-size:30px;text-align:center;' title='{m[4] or 'Medicine'}'>{medicine_icon}</div>",
                    unsafe_allow_html=True,
                )

# --------------------------- REMINDERS ---------------------------
elif page == "Reminders":
    st.subheader("Reminder planner")
    st.caption("Enter the schedule provided by your healthcare professional. MediTrack does not choose doses or schedules.")
    meds = medicines_all()
    opts = {"General reminder (not linked)": None}
    opts.update({f"{m[1]} (ID {m[0]})": m[0] for m in meds})
    with st.form("reminder_form", clear_on_submit=True):
        selected_label = st.selectbox("Link to medicine", list(opts))
        title = st.text_input("Reminder title", placeholder="Example: Scheduled medicine")
        c1, c2 = st.columns(2)
        rd = c1.date_input("Start date", value=date.today())
        rt = c2.time_input("Reminder time", value=time(9, 0))
        repeat = st.selectbox("Repeat", ["Once", "Daily", "Weekly"])
        ok = st.form_submit_button("Create reminder", use_container_width=True)
        if ok:
            if not title.strip(): st.error("Enter a reminder title.")
            elif rd < date.today(): st.error("Choose today or a future start date.")
            else:
                add_reminder(opts[selected_label], title.strip(), rd, rt, repeat)
                st.success("Reminder saved."); st.rerun()
    st.markdown("---")
    st.markdown("### Upcoming and due reminders")
    now = datetime.now()
    upcoming = []
    for rem in reminders_all():
        upcoming.extend(occurrences(rem, date.today(), date.today()+timedelta(days=7)))
    upcoming.sort(key=lambda x: x[1])
    if not upcoming: st.info("No reminders scheduled for the next seven days.")
    for rem, scheduled in upcoming:
        dt = datetime.strptime(scheduled, "%Y-%m-%d %H:%M")
        event = event_for(rem[0], scheduled)
        if not event and dt < now:
            status = "Missed"
        else:
            status = event[0] if event else ("Due" if dt.date() == date.today() else "Upcoming")
        with st.container(border=True):
            st.markdown(f"**{rem[7] or rem[2]} — {scheduled}**")
            st.caption(f"{rem[5]} · {status}")
            if not event and dt <= now:
                c1, c2 = st.columns(2)
                if c1.button("Mark taken", key=f"taken_{rem[0]}_{scheduled}"):
                    record_dose(rem, scheduled, "Taken"); st.rerun()
                if c2.button("Mark skipped", key=f"skip_{rem[0]}_{scheduled}"):
                    record_dose(rem, scheduled, "Skipped"); st.rerun()
            if rem[5] == "Once" and st.button("Delete reminder", key=f"delrem{rem[0]}"):
                delete_reminder(rem[0]); st.rerun()
    st.caption("Missed is calculated when a scheduled time has passed without a recorded intake. It is not a medical judgement.")

# --------------------------- INTAKE HISTORY ---------------------------
elif page == "Intake History":
    st.subheader("Medicine intake history")
    st.caption("Your records show what you marked as taken or skipped. Past unrecorded doses are displayed as missed.")
    rows = dose_history()
    # Add derived missed events from recent past occurrences without pretending they were recorded.
    derived = []
    now = datetime.now()
    for rem in reminders_all():
        for _, scheduled in occurrences(rem, date.today()-timedelta(days=30), date.today()):
            dt = datetime.strptime(scheduled, "%Y-%m-%d %H:%M")
            if dt < now and not event_for(rem[0], scheduled):
                derived.append((rem[7] or rem[2], scheduled, "Missed", "Automatically identified from an unrecorded past reminder"))
    all_rows = [(a,b,c,d) for a,b,c,d in rows] + derived
    all_rows.sort(key=lambda x: x[1], reverse=True)
    if not all_rows: st.info("No intake history yet. Mark a scheduled dose as taken or skipped in Reminders.")
    else:
        st.metric("Recorded / identified dose events", len(all_rows))
        st.markdown("### Intake status chart")
        chart_counts = {"Taken": 0, "Skipped": 0, "Missed": 0}
        daily_counts = {}
        for name, scheduled, status, recorded in all_rows:
            if status in chart_counts:
                chart_counts[status] += 1
            day_key = scheduled[:10]
            daily_counts[day_key] = daily_counts.get(day_key, 0) + 1
        # Theme-aware, interactive doughnut chart for intake status.
        dark_mode = st.get_option("theme.base") == "dark"
        chart_font = "#F3F6FA" if dark_mode else "#243447"
        chart_template = "plotly_dark" if dark_mode else "plotly_white"
        status_colors = {
            "Taken": "#16A6A1",
            "Skipped": "#F2B84B",
            "Missed": "#E06B75",
        }
        status_data = [
            {"Status": key, "Count": value}
            for key, value in chart_counts.items()
            if value > 0
        ]
        if status_data:
            fig = px.pie(
                status_data,
                names="Status",
                values="Count",
                hole=0.68,
                color="Status",
                color_discrete_map=status_colors,
                title="Intake status distribution",
                hover_data={"Count": True},
            )
            fig.update_traces(
                textposition="outside",
                textinfo="label+percent",
                hole=0.68,
                marker=dict(line=dict(color="rgba(128,128,128,.18)", width=2)),
                hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
            )
            fig.update_layout(
                template=chart_template,
                showlegend=True,
                legend_title_text="Dose status",
                height=390,
                margin=dict(t=65, b=25, l=25, r=25),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=chart_font, size=13),
                title=dict(x=0.02, xanchor="left"),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "responsive": True})
        else:
            st.info("No intake status counts are available yet.")

        st.markdown("### Daily intake activity")
        daily_rows = [
            {"Date": day, "Dose events": count}
            for day, count in sorted(daily_counts.items())
        ]
        if daily_rows:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=[row["Date"] for row in daily_rows],
                y=[row["Dose events"] for row in daily_rows],
                mode="lines+markers",
                name="Dose events",
                line=dict(color="#16A6A1", width=3, shape="spline"),
                marker=dict(size=8, color="#16A6A1", line=dict(color="#FFFFFF", width=1)),
                fill="tozeroy",
                fillcolor="rgba(22,166,161,0.16)",
                hovertemplate="<b>%{x}</b><br>Dose events: %{y}<extra></extra>",
            ))
            fig.update_layout(
                template=chart_template,
                title=dict(text="Daily intake trend", x=0.02, xanchor="left"),
                xaxis_title="Date",
                yaxis_title="Dose events",
                height=370,
                margin=dict(t=65, b=45, l=45, r=25),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=chart_font, size=13),
                hovermode="x unified",
                showlegend=False,
            )
            fig.update_xaxes(showgrid=False, tickangle=-25)
            fig.update_yaxes(rangemode="tozero", gridcolor="rgba(128,128,128,.18)")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "responsive": True})
        else:
            st.info("Daily activity will appear after intake events are recorded.")
        for name, scheduled, status, recorded in all_rows:
            with st.container(border=True):
                c1,c2 = st.columns([3,1])
                c1.markdown(f"**{name}**")
                c1.caption(f"Scheduled: {scheduled} · Recorded: {recorded}")
                c2.markdown(f"**{status}**")
        csv_buffer = io.StringIO()
        writer = csv.writer(csv_buffer)
        writer.writerow(["Medicine", "Scheduled for", "Status", "Recorded at"])
        writer.writerows(all_rows)
        st.download_button("Download intake history (CSV)", data=csv_buffer.getvalue(), file_name="meditrack_intake_history.csv", mime="text/csv")

# --------------------------- AI ASSISTANT ---------------------------
elif page == "AI Assistant":
    st.subheader("💬 Medicine information assistant")
    st.caption("Short, general medicine information in English or Urdu.")
    lang = st.selectbox("Response language", ["English", "Urdu"])
    st.info("General information only. Do not use this app for diagnosis, choosing a medicine, or changing a prescribed dose. Confirm important details with a pharmacist or clinician.")
    st.caption("Enter a medicine name in your question to ask about it.")
    st.caption(f"AI provider: Groq · Chat model: {CHAT_MODEL} · Voice recognition: Whisper")
    with st.expander("🎙️ Ask using your voice"):
        recording = st.audio_input("Record a short question")
        if recording and st.button("Transcribe voice with Whisper"):
            try:
                with st.spinner("Recognising speech..."):
                    st.session_state.voice_text = speech_to_text(recording, lang)
            except Exception as e:
                st.error(f"Speech recognition failed: {e}")
        if st.session_state.voice_text:
            st.text_area("Recognised words — review before sending", key="voice_text")
            st.button("Clear voice input", key="clear_voice_input_button", on_click=clear_voice_input)
    question = st.text_area("Your medicine question", placeholder="Example: What is this medicine commonly used for?", height=90)
    if st.button("Ask MediTrack", type="primary", use_container_width=True):
        q = question.strip() or st.session_state.voice_text.strip()
        if not q:
            st.warning("Type or record a question first.")
        elif len(q) > 1800:
            st.warning("Please keep the question under 1,800 characters.")
        else:
            try:
                with st.spinner("Preparing a short answer..."):
                    answer = chat_answer(q, lang, st.session_state.messages)
                st.session_state.messages.extend([{"role":"user","content":q},{"role":"assistant","content":answer}])
                st.session_state.last_answer = answer
                log_event("AI question", q[:160])
            except Exception as e:
                st.error(f"AI request failed: {e}")
    if st.session_state.messages:
        st.markdown("### Conversation")
        for msg in st.session_state.messages[-10:]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
    if st.session_state.last_answer and st.button("🔊 Speak latest answer"):
        try:
            with st.spinner("Preparing speech..."):
                audio = speak(st.session_state.last_answer, lang)
            st.audio(audio, format="audio/mp3")
        except Exception as e:
            st.error(f"Text-to-speech is unavailable: {e}")
    st.button("Clear conversation", on_click=clear_conversation)

# --------------------------- MEDICINE REPORTS ---------------------------
elif page == "Medicine Reports":
    st.subheader("Public medicine-label information")
    st.caption("Searches US FDA label records. This may not cover the exact products sold in Pakistan.")
    med_name = st.text_input("Medicine name or active ingredient", placeholder="Enter exact name from package")
    if st.button("Find label information", type="primary"):
        if not med_name.strip(): st.warning("Enter a medicine name.")
        else:
            try:
                response = requests.get("https://api.fda.gov/drug/label.json", params={"search":f'openfda.generic_name:"{med_name.strip()}" OR openfda.brand_name:"{med_name.strip()}"',"limit":3}, timeout=15)
                if response.status_code == 404: st.warning("No matching FDA label found. The database may not cover this product.")
                else:
                    response.raise_for_status()
                    for rec in response.json().get("results", []):
                        fda = rec.get("openfda", {})
                        st.markdown("### " + ", ".join(fda.get("brand_name", []) or fda.get("generic_name", []) or ["Medicine label"]))
                        st.caption("Source: US FDA drug label database")
                        for field, label in [("indications_and_usage","Indications and usage"),("warnings","Warnings"),("contraindications","Contraindications"),("adverse_reactions","Adverse reactions"),("when_using","When using")]:
                            values = rec.get(field, [])
                            if values:
                                with st.expander(label): st.write(values[0][:3000])
                        st.warning("US label data may not match the local package leaflet in Pakistan. Verify locally with a pharmacist.")
                log_event("Medicine report search", med_name.strip())
            except requests.RequestException as e: st.error(f"Could not reach the label database: {e}")
            except Exception as e: st.error(f"Search failed: {e}")

# --------------------------- ACTIVITY HISTORY ---------------------------
elif page == "Activity History":
    st.subheader("Application activity")
    history = activity_all()
    if not history: st.info("No activity recorded yet.")
    for category, details, created in history:
        with st.container(border=True):
            st.markdown(f"**{category}**"); st.write(details); st.caption(created)

# --------------------------- SETTINGS ---------------------------
elif page == "Settings & About":
    st.subheader("Settings and about MediTrack")
    st.markdown("### AI configuration")
    st.write(f"Groq chat model: `{CHAT_MODEL}`")
    st.write(f"Speech recognition: `{WHISPER_MODEL}`")
    st.write("Text-to-speech: Edge TTS with gTTS fallback (English / Urdu)")
    st.markdown("### Required API secret")
    st.code('GROQ_API_KEY = "your_groq_key"', language="toml")
    st.caption("Add your Groq API key in Streamlit Secrets. Never publish your real key in GitHub. Free API limits may apply.")
    st.markdown("### Guest privacy")
    st.info("MediTrack creates a separate anonymous workspace for each active Streamlit browser session. No username or password is required. The workspace is not an account and is not shared intentionally with other sessions.")
    st.warning("Guest workspaces are temporary. Data may be lost when the session ends, the app restarts, or the hosting service recycles its temporary storage. Data does not follow you to another device. Do not enter real patient records or sensitive health information. Do not enter real patient records or sensitive health information.")
    st.markdown("### Important limitations")
    st.markdown("- MediTrack provides general medicine information and personal organization tools; it is not a medical device or substitute for professional care.\n- AI answers may be incomplete or incorrect. Verify important details with a pharmacist or qualified clinician.\n- MediTrack does not diagnose, prescribe, calculate personal doses, or recommend treatment changes.\n- Reminders appear while the app is open; background push notifications and SMS are not sent.\n- Medicine information may not cover every product available in Pakistan.")
    st.markdown("### Technology")
    st.write("Python · Streamlit · Groq AI · Whisper · Edge TTS · gTTS · SQLite · Plotly")

st.markdown("---")
st.caption("MediTrack · Medicine organization and information · Always verify medicine information with a qualified healthcare professional.")
