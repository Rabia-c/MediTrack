import os, io, re, json, uuid, asyncio, hashlib, base64, unicodedata, xml.etree.ElementTree as ET
from datetime import datetime, date, time, timedelta

import requests
import streamlit as st
import plotly.express as px
from groq import Groq
from gtts import gTTS
import edge_tts
from PIL import Image

st.set_page_config(page_title="MediTrack", page_icon="✚", layout="wide")

# ----------------------------- CONFIG -----------------------------
CHAT_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = "qwen/qwen3.8-27b"
WHISPER_MODEL = "whisper-large-v3"
def get_secret(key, default=""):
    try:
        return st.secrets.get(key, os.getenv(key, default))
    except Exception:
        return os.getenv(key, default)

SB_URL = get_secret("SUPABASE_URL").rstrip("/")
st_sb_key = get_secret("SUPABASE_ANON_KEY")
GROQ_KEY = get_secret("GROQ_API_KEY")

# ----------------------------- THEME -----------------------------
if "theme_choice" not in st.session_state:
    st.session_state.theme_choice = "System"
THEMES = {
    "Light": {"bg":"#F4F7FB", "surface":"#FFFFFF", "text":"#172B45", "muted":"#62748A", "line":"#E1E8F0", "accent":"#087F8C", "sidebar":"#142A43"},
    "Dark": {"bg":"#101A28", "surface":"#1A293A", "text":"#F1F5F9", "muted":"#B4C2D1", "line":"#33465B", "accent":"#42C7C0", "sidebar":"#0C1522"},
    "System": {"bg":"#F4F7FB", "surface":"#FFFFFF", "text":"#172B45", "muted":"#62748A", "line":"#E1E8F0", "accent":"#087F8C", "sidebar":"#142A43"},
}
t = THEMES[st.session_state.theme_choice]
css = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root{{--bg:{t['bg']};--surface:{t['surface']};--text:{t['text']};--muted:{t['muted']};--line:{t['line']};--accent:{t['accent']};--side:{t['sidebar']}}}
html,body,[class*="css"]{{font-family:'DM Sans',sans-serif}}
.stApp{{background:var(--bg);color:var(--text)}} .block-container{{max-width:1450px;padding-top:1.4rem;padding-bottom:3rem}}
h1,h2,h3,h4,p,label,span,li{{color:var(--text)}}
[data-testid="stSidebar"]{{background:var(--side)}} [data-testid="stSidebar"] *{{color:#F4F8FC!important}}
[data-testid="stSidebar"] [data-testid="stRadio"] label{{padding:.5rem .65rem;border-radius:10px}}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{{background:#ffffff18}}
.hero{{background:linear-gradient(115deg,#142A43,#1E5367,#087F8C);padding:27px 30px;border-radius:20px;margin-bottom:22px;color:white}}
.hero *{{color:white!important}} .hero h1{{font-size:2.2rem;margin:0;font-weight:800}}
[data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"], div[data-testid="stForm"]{{background:var(--surface);border:1px solid var(--line)!important;border-radius:15px;padding:14px}}
[data-testid="stMetric"] label,[data-testid="stMetric"] [data-testid="stMetricValue"]{{color:var(--text)!important}}
.stButton>button,.stFormSubmitButton>button,.stDownloadButton>button{{background:var(--accent);color:white;border:0;border-radius:10px;font-weight:700;min-height:2.55rem}}
.stButton>button:hover,.stFormSubmitButton>button:hover{{filter:brightness(1.08);color:white}}
input,textarea,[data-baseweb="select"]>div{{background:var(--surface)!important;color:var(--text)!important;border-color:var(--line)!important;border-radius:9px!important}}
[data-testid="stCaptionContainer"]{{color:var(--muted)!important}} hr{{border-color:var(--line)}}
.pill{{display:inline-block;background:#0B8C8C22;color:var(--accent)!important;border-radius:30px;padding:4px 10px;font-size:11px;font-weight:800}}
</style>"""
if st.session_state.theme_choice == "System":
    css += """<style>@media(prefers-color-scheme:dark){:root{--bg:#101A28;--surface:#1A293A;--text:#F1F5F9;--muted:#B4C2D1;--line:#33465B;--accent:#42C7C0;--side:#0C1522}}</style>"""
st.markdown(css, unsafe_allow_html=True)

# ----------------------------- SUPABASE -----------------------------
def config_ok():
    return bool(SB_URL and st_sb_key)

def api_headers(token=None, prefer=None):
    h = {"apikey": st_sb_key, "Authorization": f"Bearer {token or st_sb_key}", "Content-Type":"application/json"}
    if prefer: h["Prefer"] = prefer
    return h

def auth_request(path, payload=None, token=None):
    url = f"{SB_URL}/auth/v1/{path}"
    r = requests.post(url, json=payload or {}, headers=api_headers(token), timeout=20)
    if not r.ok:
        try: msg = r.json().get("msg") or r.json().get("message") or r.json().get("error_description") or r.text
        except Exception: msg = r.text
        raise RuntimeError(str(msg)[:500])
    return r.json() if r.content else {}

def rest_request(table, method="GET", params=None, payload=None, token=None, prefer=None):
    if not config_ok(): raise RuntimeError("Supabase is not configured. Add SUPABASE_URL and SUPABASE_ANON_KEY in Streamlit Secrets.")
    url = f"{SB_URL}/rest/v1/{table}"
    r = requests.request(method, url, params=params, json=payload, headers=api_headers(token, prefer), timeout=25)
    if not r.ok:
        try: msg = r.json().get("message") or r.json().get("details") or r.text
        except Exception: msg = r.text
        raise RuntimeError(f"Database request failed: {str(msg)[:500]}")
    if not r.content: return []
    try: return r.json()
    except Exception: return []

def current_token(): return st.session_state.get("access_token")
def current_uid(): return st.session_state.get("user_id")
def db_get(table, params=None): return rest_request(table, "GET", params=params or {"select":"*", "order":"created_at.desc"}, token=current_token())
def db_insert(table, values): return rest_request(table, "POST", payload=values, token=current_token(), prefer="return=representation")
def db_update(table, row_id, values): return rest_request(table, "PATCH", params={"id":f"eq.{row_id}"}, payload=values, token=current_token(), prefer="return=representation")
def db_delete(table, row_id): return rest_request(table, "DELETE", params={"id":f"eq.{row_id}"}, token=current_token(), prefer="return=minimal")

def log_event(category, details):
    try: db_insert("activity", {"owner_id":current_uid(),"category":category,"details":str(details)[:400],"created_at":datetime.now().isoformat()})
    except Exception: pass

def load_medicines(): return db_get("medicines", {"select":"*","order":"name.asc"})
def load_reminders(): return db_get("reminders", {"select":"*","order":"remind_date.asc,remind_time.asc"})
def load_doses(): return db_get("dose_events", {"select":"*","order":"scheduled_for.desc","limit":"500"})
def display_dt(value):
    try: return datetime.fromisoformat(value).strftime("%d %b %Y, %I:%M %p")
    except Exception: return str(value)


def prepare_medicine_image(uploaded_file, max_side=1100):
    """Resize and compress an uploaded medicine photo for Supabase text storage."""
    if uploaded_file is None:
        return None
    try:
        img = Image.open(uploaded_file).convert("RGB")
        img.thumbnail((max_side, max_side))
        output = io.BytesIO()
        img.save(output, format="JPEG", quality=78, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")
    except Exception as exc:
        raise ValueError("The image could not be processed. Please upload a JPG or PNG image.") from exc


def open_saved_medicine_image(image_data):
    """Decode a stored medicine image data URI for Streamlit display."""
    if not image_data or "," not in image_data:
        raise ValueError("No valid saved image is available.")
    encoded = image_data.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(encoded)))


def analyze_medicine_packet(uploaded_file, language="English"):
    """Use Groq vision to read visible medicine-packaging text without guessing."""
    client = groq_client()
    if not client:
        raise RuntimeError("Add GROQ_API_KEY in Streamlit Secrets to enable AI image analysis.")
    image_bytes = uploaded_file.getvalue()
    if not image_bytes:
        raise RuntimeError("The selected image is empty.")
    if len(image_bytes) > 8 * 1024 * 1024:
        raise RuntimeError("Please use an image smaller than 8 MB.")
    mime = getattr(uploaded_file, "type", "") or "image/jpeg"
    if mime not in ("image/jpeg", "image/png", "image/webp"):
        mime = "image/jpeg"
    encoded = base64.b64encode(image_bytes).decode("ascii")
    prompt = (
        "Inspect this image of a medicine package. First transcribe only the clearly visible text. "
        "Then organize any readable information under: Product/brand name, active ingredient, strength, "
        "dosage form, manufacturer, visible expiry/batch details, and general medicine information. "
        "Do not infer missing details from a brand name or image appearance. Clearly mark every unreadable "
        "or uncertain field as 'Not clear from image'. Do not provide a personal dose, treatment plan, "
        "diagnosis, or advice to start/stop a medicine. Explain that package text and AI interpretation "
        "must be checked against the actual leaflet and with a pharmacist. Reply in " + language + "."
    )
    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}
            ]
        }],
        temperature=0.1,
        max_completion_tokens=900
    )
    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("The image-reading service returned an empty response.")
    return answer.strip()

def add_activity_dose(reminder, scheduled, status):
    old = db_get("dose_events", {"select":"id","reminder_id":f"eq.{reminder['id']}","scheduled_for":f"eq.{scheduled}","limit":"1"})
    payload={"owner_id":current_uid(),"reminder_id":reminder["id"],"medicine_id":reminder.get("medicine_id"),"medicine_name":reminder.get("medicine_name") or reminder["title"],"scheduled_for":scheduled,"status":status,"recorded_at":datetime.now().isoformat()}
    if old: db_update("dose_events", old[0]["id"], payload)
    else: db_insert("dose_events", payload)
    log_event(f"Dose {status.lower()}", payload["medicine_name"])

def occurrences(rem, start_day, end_day):
    start=date.fromisoformat(rem["remind_date"]); day=max(start,start_day); out=[]
    while day<=end_day:
        rule=rem.get("repeat_rule","Once")
        include=rule=="Daily" or (rule=="Weekly" and day.weekday()==start.weekday()) or (rule=="Once" and day==start)
        if include: out.append(f"{day.isoformat()} {rem['remind_time'][:5]}")
        if rule=="Once" and day>=start: break
        day+=timedelta(days=1)
    return out

def groq_client(): return Groq(api_key=GROQ_KEY) if GROQ_KEY else None
SAFETY_PROMPT="""You are MediTrack's medicine information assistant. Answer medicine-information questions only. Give the direct answer first in 2 to 5 short sentences or a few brief bullets. Use simple language and avoid unnecessary background. Provide general educational information, not diagnosis, prescribing, personal dosing, or treatment changes. Never calculate an individual dose or advise starting/stopping a medicine. Do not identify loose tablets from appearance. State uncertainty, distinguish general information from verified label facts, and advise checking the local package leaflet with a pharmacist or qualified clinician. For urgent symptoms, advise contacting local emergency services or a qualified professional. Do not invent citations or claim global availability."""
def ask_ai(question, language, history):
    client=groq_client()
    if not client: raise RuntimeError("Add GROQ_API_KEY in Streamlit Secrets to enable AI features.")
    msgs=[{"role":"system","content":SAFETY_PROMPT+f" Reply in {language}."}]
    msgs.extend(history[-8:]); msgs.append({"role":"user","content":question})
    res=client.chat.completions.create(model=CHAT_MODEL,messages=msgs,temperature=.2,max_completion_tokens=350)
    answer=res.choices[0].message.content
    if not answer: raise RuntimeError("The AI returned an empty response. Try again.")
    return answer.strip()

def bilingual_medicine_info(name, ingredient="", strength=""):
    client=groq_client()
    if not client: raise RuntimeError("Add GROQ_API_KEY in Streamlit Secrets to enable bilingual medicine information.")
    details=f"Medicine: {name}. Active ingredient: {ingredient or 'not provided'}. Strength: {strength or 'not provided'}."
    prompt=("Give concise, general medicine education in BOTH English and Urdu. Use these sections in each language: "
            "What it is commonly used for, how it works, common side effects, important precautions. "
            "Do not give dosage instructions, do not tell the user to start/stop/change treatment, and do not assume a brand's ingredient or strength. "
            "If the exact medicine or ingredient is uncertain, say so clearly and ask the user to check the package. "
            "Keep each language brief and easy to understand. Mark that details can vary by country and product.\n\n"+details)
    res=client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role":"system","content":SAFETY_PROMPT+" Provide the requested bilingual reference summary."},
                  {"role":"user","content":prompt}],
        temperature=.15,max_completion_tokens=700)
    answer=res.choices[0].message.content
    if not answer: raise RuntimeError("The medicine information service returned an empty answer.")
    return answer.strip()

def speech_to_text(audio, language):
    client=groq_client()
    if not client: raise RuntimeError("Add GROQ_API_KEY in Streamlit Secrets.")
    mime=getattr(audio,"type","") or "audio/wav"; ext="webm" if "webm" in mime else "mp4" if "mp4" in mime else "wav"
    res=client.audio.transcriptions.create(file=(f"question.{ext}",audio.getvalue()),model=WHISPER_MODEL,response_format="json",language="ur" if language=="Urdu" else "en")
    return res.text

def speak(text, language):
    # Remove markdown, URLs, emoji and decorative symbols before speech synthesis.
    clean=re.sub(r"https?://\S+", " ", str(text))
    clean=re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", clean)
    clean=re.sub(r"[`*_#>~|]", " ", clean)
    # Keep a pause between sentences; remove punctuation and symbol characters
    # so the voice reads the words rather than names of signs or formatting.
    clean=re.sub(r"[.!?؟۔]+", "\n", clean)
    clean=re.sub(r"(?<=\d)[.,](?=\d)", "DECIMALPOINT", clean)
    cleaned=[]
    for ch in clean:
        category=unicodedata.category(ch)[0]
        cleaned.append(ch if category not in {"P", "S", "C"} else " ")
    clean="".join(cleaned).replace("DECIMALPOINT", " point ")
    clean=re.sub(r"[\t\r ]+", " ", clean)
    clean=re.sub(r" *\n *", "\n", clean).strip()[:3000]
    voice="ur-PK-UzmaNeural" if language=="Urdu" else "en-PK-AsadNeural"
    async def generate():
        c=edge_tts.Communicate(clean,voice); out=[]
        async for part in c.stream():
            if part["type"]=="audio": out.append(part["data"])
        return b"".join(out)
    try:
        data=asyncio.run(generate())
        if data: return data
    except Exception: pass
    b=io.BytesIO(); gTTS(text=clean,lang="ur" if language=="Urdu" else "en").write_to_fp(b); return b.getvalue()

def medicine_lookup(name):
    """Search public drug-label and medicine terminology services; coverage varies by country."""
    result={"labels":[],"terms":[],"medline":[],"errors":[]}
    try:
        r=requests.get("https://api.fda.gov/drug/label.json",params={"search":f'openfda.generic_name:"{name}" OR openfda.brand_name:"{name}"',"limit":3},timeout=12)
        if r.ok: result["labels"]=r.json().get("results",[])
        elif r.status_code!=404: result["errors"].append("FDA label service unavailable")
    except Exception: result["errors"].append("FDA label service unavailable")
    try:
        r=requests.get("https://rxnav.nlm.nih.gov/REST/drugs.json",params={"name":name},timeout=12)
        if r.ok:
            groups=r.json().get("drugGroup",{}).get("conceptGroup",[])
            for group in groups:
                result["terms"].extend(group.get("conceptProperties",[])[:8])
            # Link matched RxNorm concepts to MedlinePlus patient education pages.
            for concept in result["terms"][:3]:
                try:
                    mp=requests.get("https://connect.medlineplus.gov/service",params={
                        "mainSearchCriteria.v.cs":"2.16.840.1.113883.6.88",
                        "mainSearchCriteria.v.c":concept.get("rxcui",""),
                        "mainSearchCriteria.v.dn":concept.get("name",name),
                        "informationRecipient.languageCode.c":"en",
                        "knowledgeResponseType":"application/atom+xml"
                    },headers={"Accept":"application/atom+xml"},timeout=10)
                    if mp.ok and mp.text.strip():
                        root=ET.fromstring(mp.text)
                        ns={"a":"http://www.w3.org/2005/Atom"}
                        for entry in root.findall("a:entry",ns)[:3]:
                            title=entry.findtext("a:title",default="MedlinePlus medicine information",namespaces=ns)
                            link=entry.find("a:link",ns)
                            if link is not None and link.attrib.get("href"):
                                result["medline"].append({"title":title,"url":link.attrib["href"]})
                except Exception:
                    pass
    except Exception: result["errors"].append("RxNorm service unavailable")
    return result

# ----------------------------- AUTH -----------------------------
def make_login_email(name, pin=None):
    """
    Create a private, consistent Supabase login ID.
    Including the PIN-derived hash allows two people to use the same display
    name when they choose different PINs. The PIN itself is never placed in
    the email identifier.
    """
    clean = re.sub(r"[^a-z0-9]", "", name.lower())
    if len(clean) < 3:
        raise ValueError("Please use a name with at least 3 English letters or numbers.")
    if pin is None:
        # Legacy ID, kept only so profiles created by the previous app can log in.
        return clean + "@meditrack.local"
    digest = hashlib.sha256((clean + ":" + pin).encode("utf-8")).hexdigest()[:20]
    return "u" + digest + "@meditrack.app"

def make_name_login_email(name):
    """Stable internal Supabase email for accounts that choose not to provide an email."""
    clean = re.sub(r"[^a-z0-9]", "", name.lower())
    if len(clean) < 3:
        raise ValueError("Please use a name with at least 3 English letters or numbers.")
    digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()[:24]
    return "n" + digest + "@meditrack.name"

def auth_screen():
    st.markdown("<div class='hero'><h1>✚ MediTrack</h1><p>Your personal medicine organizer</p></div>",unsafe_allow_html=True)
    st.subheader("Welcome")
    st.write("Sign in with your name and password, or use your email address if you prefer.")
    tab1, tab2 = st.tabs(["Login", "Create profile"])

    with tab1:
        with st.form("login_form"):
            name = st.text_input("Your name (for name-based login)", key="login_name")
            email = st.text_input("Email address (optional)", key="login_email", placeholder="name@example.com")
            password = st.text_input("Password", type="password", key="login_password")
            submit = st.form_submit_button("Login", type="primary", use_container_width=True)
        if submit:
            if not password:
                st.error("Enter your password.")
            elif not email.strip() and not name.strip():
                st.error("Enter your name or email address.")
            else:
                try:
                    if email.strip():
                        login_ids = [email.strip().lower()]
                    else:
                        login_ids = [make_name_login_email(name.strip())]
                        # Backward compatibility with accounts created by earlier
                        # MediTrack versions using a PIN-derived internal email.
                        try:
                            login_ids.append(make_login_email(name.strip(), password))
                            login_ids.append(make_login_email(name.strip()))
                        except ValueError:
                            raise
                    data = None
                    last_error = None
                    for login_id in dict.fromkeys(login_ids):
                        try:
                            data = auth_request("token?grant_type=password", {"email": login_id, "password": password})
                            st.session_state.user_email = login_id
                            break
                        except Exception as auth_error:
                            last_error = auth_error
                    if not data:
                        raise RuntimeError(str(last_error or "Login failed"))
                    st.session_state.access_token = data["access_token"]
                    st.session_state.refresh_token = data.get("refresh_token", "")
                    st.session_state.user_id = data["user"]["id"]
                    st.session_state.profile_name = data["user"].get("user_metadata", {}).get("display_name", name.strip() or email.strip())
                    st.session_state.chat_messages = []
                    st.rerun()
                except Exception:
                    st.error("Login failed. Check your name/email and password, or create a profile first.")

    with tab2:
        with st.form("signup_form"):
            name2 = st.text_input("Choose your name", key="signup_name")
            email2 = st.text_input("Email address (optional)", key="signup_email", placeholder="name@example.com")
            password2 = st.text_input("Create a password", type="password", key="signup_password")
            confirm = st.text_input("Confirm password", type="password", key="signup_confirm")
            submit2 = st.form_submit_button("Create my profile", type="primary", use_container_width=True)
        if submit2:
            if not name2.strip():
                st.error("Enter your name.")
            elif len(password2) < 8:
                st.error("Choose a password with at least 8 characters.")
            elif password2 != confirm:
                st.error("The passwords do not match.")
            else:
                try:
                    login_id = email2.strip().lower() if email2.strip() else make_name_login_email(name2.strip())
                    data = auth_request("signup", {"email": login_id, "password": password2, "data": {"display_name": name2.strip()}})
                    if data.get("access_token") and data.get("user"):
                        st.session_state.access_token = data["access_token"]
                        st.session_state.refresh_token = data.get("refresh_token", "")
                        st.session_state.user_id = data["user"]["id"]
                        st.session_state.user_email = login_id
                        st.session_state.profile_name = name2.strip()
                        st.session_state.chat_messages = []
                        st.success("Your profile is ready.")
                        st.rerun()
                    else:
                        st.success("Profile created. If email confirmation is enabled, confirm your email first; otherwise log in with your name/email and password.")
                except Exception as e:
                    message = str(e)
                    if "already registered" in message.lower() or "already exists" in message.lower():
                        st.error("An account with these details already exists. Try Login.")
                    elif "email" in message.lower() and ("invalid" in message.lower() or "confirm" in message.lower()):
                        st.error("Supabase rejected the internal login address. In Supabase Authentication settings, turn OFF email confirmation for name-only accounts. Details: " + message[:250])
                    else:
                        st.error("Profile creation failed. Supabase says: " + message[:350])
    st.caption("Use a unique name for name-based login. Email is optional. Choose a password you do not use for banking or other important accounts.")

if not config_ok():
    st.markdown("<div class='hero'><h1>✚ MediTrack</h1><p>Setup required</p></div>",unsafe_allow_html=True)
    st.error("MediTrack needs a Supabase project before profiles and permanent cloud storage can work.")
    st.markdown("Add `SUPABASE_URL` and `SUPABASE_ANON_KEY` to Streamlit Secrets after completing the setup instructions provided with this app.")
    st.stop()

if not current_token() or not current_uid():
    auth_screen(); st.stop()

# Verify the token remains valid; if not, ask the user to sign in again.
try:
    verify=requests.get(f"{SB_URL}/auth/v1/user",headers=api_headers(current_token()),timeout=12)
    if not verify.ok: raise RuntimeError("Session expired")
except Exception:
    for k in ("access_token","refresh_token","user_id","user_email","profile_name"): st.session_state.pop(k,None)
    st.warning("Your session expired. Please sign in again. Your saved cloud data is unchanged.")
    auth_screen(); st.stop()

# Apply navigation requests before creating the sidebar radio widget.
if st.session_state.pop("go_to_medicine_info", False):
    st.session_state.menu_choice = "🌍 Medicine Information"

# ----------------------------- SIDEBAR -----------------------------
with st.sidebar:
    st.markdown("<div style='font-size:27px;font-weight:800;color:#fff'>✚ MediTrack</div><div style='font-size:11px;letter-spacing:1.5px;color:#C4D5E5'>SMART MEDICINE MANAGEMENT</div>",unsafe_allow_html=True)
    st.caption(f"Profile: {st.session_state.get('profile_name') or st.session_state.get('user_email','')}")
    if st.button("Sign out",use_container_width=True):
        try: auth_request("logout",{},token=current_token())
        except Exception: pass
        for k in ("access_token","refresh_token","user_id","user_email","profile_name","chat_messages","last_answer"): st.session_state.pop(k,None)
        st.rerun()
    st.divider()
    st.session_state.theme_choice=st.selectbox("Appearance",["System","Light","Dark"],index=["System","Light","Dark"].index(st.session_state.theme_choice))
    page=st.radio("MENU",["📊 Dashboard","💊 My Medicines","⏰ Reminders","🗓️ Intake History","🤖 AI Assistant","🌍 Medicine Information","🕘 Activity History","⚙️ Settings"],key="menu_choice")
    page=page.split(" ",1)[1]

# ----------------------------- LOAD USER DATA -----------------------------
try:
    meds=load_medicines(); reminders=load_reminders(); doses=load_doses()
except Exception as e:
    st.error(f"Could not load your saved records: {e}"); st.stop()
med_by_id={m["id"]:m for m in meds}
rem_by_id={r["id"]:r for r in reminders}

st.markdown("<div class='hero'><div style='font-size:.75rem;letter-spacing:1.5px;font-weight:800;color:#B9F4ED'>YOUR PERSONAL MEDICINE ORGANIZER</div><h1>MediTrack</h1><p>Organize your medicines, reminders and intake routine in one place.</p></div>",unsafe_allow_html=True)

# ----------------------------- DASHBOARD -----------------------------
if page=="Dashboard":
    st.subheader("Your overview")
    today=date.today(); todays=[]
    for rem in reminders:
        for scheduled in occurrences(rem,today,today):
            found=next((d for d in doses if d.get("reminder_id")==rem["id"] and d.get("scheduled_for")==scheduled),None)
            dt=datetime.strptime(scheduled,"%Y-%m-%d %H:%M")
            if not found and dt<datetime.now(): status="Missed"
            else: status=found["status"] if found else "Upcoming"
            todays.append((rem,scheduled,status))
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Saved medicines",len(meds)); c2.metric("Reminders",len(reminders)); c3.metric("Taken today",sum(x[2]=="Taken" for x in todays)); c4.metric("Missed today",sum(x[2]=="Missed" for x in todays))
    st.markdown("### Today's routine")
    if not todays: st.info("No reminders scheduled for today.")
    for rem,scheduled,status in todays:
        with st.container(border=True):
            a,b=st.columns([3,1]); a.markdown(f"**{rem.get('medicine_name') or rem['title']}**"); a.caption(display_dt(scheduled.replace(' ','T')))
            b.markdown(f"**{status}**")
    if meds:
        st.markdown("### Your medicine inventory")
        chart=px.bar([{"Medicine":m["name"],"Quantity":m.get("quantity",0)} for m in meds],x="Medicine",y="Quantity",color="Medicine",title="Saved medicine quantities")
        chart.update_layout(showlegend=False,height=330); st.plotly_chart(chart,use_container_width=True)
    st.caption("MediTrack reminders are in-app only. They do not send background notifications or SMS.")

# ----------------------------- MEDICINES -----------------------------
elif page=="My Medicines":
    st.subheader("My medicines")
    edit_options={"Add a new medicine":None}
    edit_options.update({f"{m['name']} — {m.get('strength') or 'strength not entered'}":m for m in meds})
    preferred_id=st.session_state.pop("edit_medicine_id",None)
    preferred_index=next((i for i,(label,item) in enumerate(edit_options.items()) if item and item.get("id")==preferred_id),0)
    choice=st.selectbox("Choose an action",list(edit_options),index=preferred_index)
    selected=edit_options[choice]
    with st.form("medicine_form",clear_on_submit=selected is None):
        a,b=st.columns(2)
        name=a.text_input("Medicine / product name *",value=selected.get("name","") if selected else "")
        ingredient=b.text_input("Active ingredient (if known)",value=selected.get("ingredient","") if selected else "")
        strength=a.text_input("Strength as printed",value=selected.get("strength","") if selected else "")
        form=b.selectbox("Form",["Not specified","Tablet","Capsule","Syrup","Drops","Cream / ointment","Injection","Inhaler","Other"],index=(["Not specified","Tablet","Capsule","Syrup","Drops","Cream / ointment","Injection","Inhaler","Other"].index(selected.get("form","Not specified")) if selected and selected.get("form") in ["Not specified","Tablet","Capsule","Syrup","Drops","Cream / ointment","Injection","Inhaler","Other"] else 0))
        quantity=a.number_input("Quantity recorded",0,100000,int(selected.get("quantity",0)) if selected else 0)
        low_stock=b.number_input("Low-stock alert level",0,100000,int(selected.get("low_stock",5)) if selected else 5)
        expiry=a.date_input("Expiry date (optional)",value=date.fromisoformat(selected["expiry"]) if selected and selected.get("expiry") else None)
        schedule=b.text_input("Schedule note (optional)",value=selected.get("schedule","") if selected else "",placeholder="Use only the schedule provided by your clinician")
        notes=st.text_area("Notes",value=selected.get("notes","") if selected else "")
        medicine_photo=st.file_uploader("Medicine picture (optional)",type=["jpg","jpeg","png"],help="Upload a clear picture of the medicine box or bottle. The image is saved with this medicine record.")
        if selected and selected.get("image_data"):
            st.caption("Current saved picture (upload a new picture to replace it):")
            try:
                st.image(open_saved_medicine_image(selected["image_data"]),width=180)
            except Exception:
                st.caption("The previously saved picture could not be previewed.")
        save=st.form_submit_button("Update medicine" if selected else "Save medicine",type="primary",use_container_width=True)
    if save:
        if not name.strip(): st.error("Enter the medicine name.")
        else:
            payload={"owner_id":current_uid(),"name":name.strip(),"ingredient":ingredient.strip(),"strength":strength.strip(),"form":form,"quantity":int(quantity),"low_stock":int(low_stock),"expiry":expiry.isoformat() if expiry else None,"schedule":schedule.strip(),"notes":notes.strip()}
            try:
                if medicine_photo is not None:
                    payload["image_data"] = prepare_medicine_image(medicine_photo)
                elif selected:
                    payload["image_data"] = selected.get("image_data")
                if selected: db_update("medicines",selected["id"],payload)
                else: db_insert("medicines",payload)
                log_event("Medicine saved",name); st.success("Saved to your profile."); st.rerun()
            except Exception as e: st.error(str(e))
    st.markdown("### Saved medicines")
    if not meds: st.info("Your profile does not have any saved medicines yet.")
    for m in meds:
        with st.container(border=True):
            a,b,c,d=st.columns([1,4,1,1])
            if m.get("image_data"):
                try: a.image(open_saved_medicine_image(m["image_data"]),use_container_width=True)
                except Exception: a.caption("Image unavailable")
            else:
                a.markdown("💊")
            b.markdown(f"**{m['name']}**"); b.caption(" · ".join(x for x in [m.get("ingredient"),m.get("strength"),m.get("form")] if x) or "No extra details")
            b.write(f"Quantity: {m.get('quantity',0)} · Low-stock level: {m.get('low_stock',5)} · Expiry: {m.get('expiry') or 'Not entered'}")
            if m.get("notes"): b.write(m["notes"])
            if c.button("Edit",key=f"edit_{m['id']}"):
                st.session_state.edit_medicine_id=m["id"]; st.rerun()
            if d.button("Medicine info",key=f"info_{m['id']}"):
                st.session_state.info_medicine=m["name"]
                st.session_state.auto_lookup_info=True
                st.session_state.go_to_medicine_info=True
                st.rerun()
            if d.button("Delete",key=f"delete_{m['id']}"):
                try: db_delete("medicines",m["id"]); log_event("Medicine deleted",m["name"]); st.rerun()
                except Exception as e: st.error(str(e))

# ----------------------------- REMINDERS -----------------------------
elif page=="Reminders":
    st.subheader("Reminder planner")
    st.caption("Enter the schedule provided by your healthcare professional. MediTrack does not choose doses or schedules.")
    med_opts={"General reminder (not linked)":None}; med_opts.update({m["name"]:m["id"] for m in meds})
    with st.form("reminder_form",clear_on_submit=True):
        link=st.selectbox("Link to medicine",list(med_opts)); title=st.text_input("Reminder title")
        a,b=st.columns(2); d=a.date_input("Start date",value=date.today())
        default_hour=9; default_minute=0; default_period="AM"
        hcol,mcol,pcol=st.columns(3)
        hour12=hcol.selectbox("Hour",list(range(1,13)),index=8)
        minute=mcol.selectbox("Minute",list(range(0,60)),format_func=lambda x:f"{x:02d}")
        period=pcol.selectbox("AM / PM",["AM","PM"])
        hour24=(hour12 % 12) + (12 if period=="PM" else 0)
        tm=time(hour24,minute)
        repeat=st.selectbox("Repeat",["Once","Daily","Weekly"])
        save=st.form_submit_button("Create reminder",type="primary",use_container_width=True)
    if save:
        if not title.strip(): st.error("Enter a reminder title.")
        elif d<date.today(): st.error("Choose today or a future date.")
        else:
            linked=next((m for m in meds if m["id"]==med_opts[link]),None)
            try:
                db_insert("reminders",{"owner_id":current_uid(),"medicine_id":med_opts[link],"medicine_name":linked["name"] if linked else title.strip(),"title":title.strip(),"remind_date":d.isoformat(),"remind_time":tm.strftime("%H:%M:%S"),"repeat_rule":repeat})
                log_event("Reminder created",title); st.success("Reminder saved."); st.rerun()
            except Exception as e: st.error(str(e))
    st.markdown("### Scheduled reminders")
    now=datetime.now()
    for rem in reminders:
        upcoming=occurrences(rem,date.today()-timedelta(days=30),date.today()+timedelta(days=7))
        for scheduled in upcoming:
            dt=datetime.strptime(scheduled,"%Y-%m-%d %H:%M")
            event=next((x for x in doses if x.get("reminder_id")==rem["id"] and x.get("scheduled_for")==scheduled),None)
            status=event["status"] if event else ("Missed" if dt<now else "Upcoming")
            if dt<now-timedelta(days=30): continue
            with st.container(border=True):
                a,b=st.columns([3,1]); a.markdown(f"**{rem.get('medicine_name') or rem['title']}**"); a.caption(f"{display_dt(scheduled.replace(' ','T'))} · {rem.get('repeat_rule','Once')}"); b.markdown(f"**{status}**")
                if dt<=now and not event:
                    x,y=st.columns(2)
                    if x.button("Mark taken",key=f"taken_{rem['id']}_{scheduled}"):
                        try: add_activity_dose(rem,scheduled,"Taken"); st.rerun()
                        except Exception as e: st.error(str(e))
                    if y.button("Mark skipped",key=f"skip_{rem['id']}_{scheduled}"):
                        try: add_activity_dose(rem,scheduled,"Skipped"); st.rerun()
                        except Exception as e: st.error(str(e))
                if b.button("Delete reminder",key=f"delrem_{rem['id']}"):
                    try: db_delete("reminders",rem["id"]); log_event("Reminder deleted",rem["title"]); st.rerun()
                    except Exception as e: st.error(str(e))

# ----------------------------- INTAKE HISTORY -----------------------------
elif page=="Intake History":
    st.subheader("Intake history")
    st.caption("Times are shown in 12-hour format. Missed entries are derived from past reminders without a recorded status.")
    start=st.date_input("From",value=date.today()-timedelta(days=30),key="history_from"); end=st.date_input("To",value=date.today(),key="history_to")
    if start>end: st.error("The start date must be before the end date."); st.stop()
    rows=[]
    for d in doses:
        try: dt=datetime.strptime(d["scheduled_for"],"%Y-%m-%d %H:%M")
        except Exception: continue
        if start<=dt.date()<=end: rows.append({"Medicine":d.get("medicine_name",""),"Scheduled":dt.strftime("%d %b %Y, %I:%M %p"),"Status":d.get("status",""),"Recorded":display_dt(d.get("recorded_at",""))})
    for rem in reminders:
        for scheduled in occurrences(rem,start,end):
            dt=datetime.strptime(scheduled,"%Y-%m-%d %H:%M")
            if dt>=datetime.now(): continue
            exists=any(d.get("reminder_id")==rem["id"] and d.get("scheduled_for")==scheduled for d in doses)
            if not exists: rows.append({"Medicine":rem.get("medicine_name") or rem["title"],"Scheduled":dt.strftime("%d %b %Y, %I:%M %p"),"Status":"Missed","Recorded":"Automatically identified"})
    rows.sort(key=lambda x:datetime.strptime(x["Scheduled"],"%d %b %Y, %I:%M %p"),reverse=True)
    if rows:
        counts={s:sum(x["Status"]==s for x in rows) for s in ["Taken","Skipped","Missed"]}
        a,b,c=st.columns(3); a.metric("Taken",counts["Taken"]); b.metric("Skipped",counts["Skipped"]); c.metric("Missed",counts["Missed"])
        fig=px.pie([{"Status":k,"Count":v} for k,v in counts.items()],names="Status",values="Count",hole=.55,title="Intake status")
        st.plotly_chart(fig,use_container_width=True)
        fig2=px.histogram(rows,x="Scheduled",color="Status",title="Intake events over time",barmode="stack")
        st.plotly_chart(fig2,use_container_width=True)
        st.dataframe(rows,use_container_width=True,hide_index=True)
    else: st.info("No intake records found for this date range.")

# ----------------------------- AI ASSISTANT -----------------------------
elif page=="AI Assistant":
    st.subheader("AI medicine chat and voice")
    st.caption("Ask a medicine-information question by typing or recording your voice. Replies can be read aloud.")
    language=st.selectbox("Language",["English","Urdu"])
    st.info("General information only. Do not use MediTrack to diagnose, choose a medicine, or change a prescribed dose. Verify important details with a pharmacist or clinician.")
    if "chat_messages" not in st.session_state: st.session_state.chat_messages=[]
    for msg in st.session_state.chat_messages[-12:]:
        with st.chat_message(msg["role"]): st.markdown(msg["content"])
    question=st.chat_input("Ask a medicine-related question…")
    with st.expander("🎙️ Ask with your voice"):
        recording=st.audio_input("Record your question")
        if recording and st.button("Convert voice to text"):
            try: st.session_state.voice_question=speech_to_text(recording,language); st.success("Voice converted. Review the words below.")
            except Exception as e: st.error(str(e))
        if st.session_state.get("voice_question"):
            st.text_area("Recognized question",key="voice_question")
            if st.button("Send voice question"):
                question=st.session_state.voice_question
    if question:
        try:
            answer=ask_ai(question,language,st.session_state.chat_messages)
            st.session_state.chat_messages.extend([{"role":"user","content":question},{"role":"assistant","content":answer}])
            st.session_state.last_answer=answer; log_event("AI question",question[:150]); st.rerun()
        except Exception as e: st.error(f"AI request failed: {e}")
    if st.session_state.get("last_answer"):
        if st.button("🔊 Read latest answer aloud"):
            try: st.audio(speak(st.session_state.last_answer,language),format="audio/mp3")
            except Exception as e: st.error(f"Voice output unavailable: {e}")
    st.markdown("### 📷 Read a medicine packet")
    st.caption("Upload a clear picture or take a photo of the medicine package. AI will explain only details it can read.")
    packet_upload = st.file_uploader("Upload medicine packet image",type=["jpg","jpeg","png","webp"],key="packet_upload")
    packet_camera = st.camera_input("Or take a picture of the packet",key="packet_camera")
    packet_image = packet_camera if packet_camera is not None else packet_upload
    if packet_image is not None:
        st.image(packet_image,width=260,caption="Selected medicine packet")
        if st.button("Read packet with AI",type="primary",key="read_packet_ai"):
            try:
                with st.spinner("Reading visible package information…"):
                    st.session_state.packet_ai_answer = analyze_medicine_packet(packet_image,language)
                    log_event("AI packet image analysis","Medicine packet image analyzed")
            except Exception as e:
                st.error(f"Image analysis failed: {e}")
    if st.session_state.get("packet_ai_answer"):
        st.markdown("#### Packet information")
        st.markdown(st.session_state.packet_ai_answer)
        st.warning("AI may misread package text. Verify the exact product and leaflet with a pharmacist. Do not use this result to decide or change a dose.")

    if st.button("Clear chat from this session"):
        st.session_state.chat_messages=[]; st.session_state.last_answer=""; st.rerun()

# ----------------------------- MEDICINE INFO -----------------------------
elif page=="Medicine Information":
    st.subheader("Medicine information")
    st.caption("Search by medicine name or active ingredient. Public databases have different country coverage and may not match local packaging.")
    saved_names=[m["name"] for m in meds]
    query=st.text_input("Medicine name or active ingredient",value=st.session_state.get("info_medicine", ""),placeholder="e.g. paracetamol")
    if saved_names:
        chosen=st.selectbox("Or choose one of your saved medicines",["Choose a saved medicine"]+saved_names)
        if chosen!="Choose a saved medicine": query=chosen
    run_lookup = st.button("Find medicine information",type="primary")
    run_lookup = run_lookup or st.session_state.pop("auto_lookup_info", False)
    if run_lookup:
        if not query.strip(): st.warning("Enter a medicine name.")
        else:
            try:
                data=medicine_lookup(query.strip()); st.session_state.lookup_result=data; st.session_state.lookup_name=query.strip(); log_event("Medicine information search",query.strip())
                st.session_state.medicine_bilingual_summary=""
                try:
                    matched=next((m for m in meds if m["name"].lower()==query.strip().lower()),None)
                    st.session_state.medicine_bilingual_summary=bilingual_medicine_info(query.strip(),matched.get("ingredient","") if matched else "",matched.get("strength","") if matched else "")
                    st.session_state.medicine_bilingual_error=""
                except Exception as ai_error:
                    st.session_state.medicine_bilingual_error=str(ai_error)
            except Exception as e: st.error(str(e))
    if st.session_state.get("lookup_result") and st.session_state.get("lookup_name"):
        data=st.session_state.lookup_result; st.markdown(f"### {st.session_state.lookup_name}")
        st.markdown("#### Medicine overview in English and Urdu")
        if st.session_state.get("medicine_bilingual_summary"):
            st.markdown(st.session_state.medicine_bilingual_summary)
        else:
            st.warning("Bilingual summary is not available right now. " + st.session_state.get("medicine_bilingual_error", "Try again later."))
            if st.button("Retry bilingual information"):
                try:
                    matched=next((m for m in meds if m["name"].lower()==st.session_state.lookup_name.lower()),None)
                    st.session_state.medicine_bilingual_summary=bilingual_medicine_info(st.session_state.lookup_name,matched.get("ingredient","") if matched else "",matched.get("strength","") if matched else "")
                    st.session_state.medicine_bilingual_error=""; st.rerun()
                except Exception as e: st.error(str(e))
        if data["terms"]:
            st.markdown("**Medicine terminology matches**")
            for item in data["terms"][:10]: st.write(f"• {item.get('name','')} · RxCUI {item.get('rxcui','')}")
        if data.get("medline"):
            st.markdown("**Patient-friendly medicine information**")
            for item in data["medline"]:
                st.markdown(f"- [{item['title']}]({item['url']}) · MedlinePlus")
        if data["labels"]:
            for rec in data["labels"]:
                meta=rec.get("openfda",{}); st.markdown("**Label: "+", ".join(meta.get("brand_name",[]) or meta.get("generic_name",[]) or ["Medicine"])+"**")
                st.caption("Source: US FDA public drug-label database")
                for field,label in [("indications_and_usage","Common uses / indications"),("dosage_and_administration","Label administration information"),("warnings","Warnings"),("contraindications","Contraindications"),("adverse_reactions","Possible adverse reactions"),("drug_interactions","Interactions"),("storage_and_handling","Storage")]:
                    values=rec.get(field,[])
                    if values:
                        with st.expander(label): st.write(values[0][:2500])
        if not data["labels"] and not data["terms"]: st.info("No matching public record was found. Try the active ingredient or check the package leaflet with a pharmacist.")
        st.warning("Medicine information is not complete worldwide. Product names, approvals and labels vary by country. Confirm against the exact local package leaflet and a pharmacist. Do not use this information to decide or change a dose.")

# ----------------------------- ACTIVITY -----------------------------
elif page=="Activity History":
    st.subheader("Your activity")
    rows=db_get("activity",{"select":"category,details,created_at","order":"created_at.desc","limit":"150"})
    if not rows: st.info("No activity yet.")
    for row in rows:
        with st.container(border=True): st.markdown(f"**{row['category']}**"); st.write(row["details"]); st.caption(display_dt(row["created_at"]))

# ----------------------------- SETTINGS -----------------------------
elif page=="Settings":
    st.subheader("Settings")
    st.markdown("### Profile")
    st.write(f"Signed in as **{st.session_state.get('profile_name', '')}**")
    st.markdown("### Appearance")
    st.write("Choose System, Light or Dark from the sidebar. The selection applies across MediTrack.")
    st.markdown("### About MediTrack")
    st.write("MediTrack helps organize medicine information, reminders and intake records. It is not a medical device and does not diagnose, prescribe or provide personal dosing advice.")
    st.markdown("### Privacy")
    st.write("Your records are linked to your signed-in account. Database access is protected by account-based row-level security. Do not enter information you would not want stored in an online service.")
    st.markdown("### AI services")
    st.write("AI chat uses Groq. Voice recognition uses Whisper. Speech output uses Edge TTS with a gTTS fallback. Service availability and free-tier limits may vary.")

st.markdown("---")
st.caption("MediTrack · Keep your medicine records organized. Verify medicine information with a qualified healthcare professional.")

  

       
