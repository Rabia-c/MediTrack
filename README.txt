MEDITRACK - FINAL APP FILES

Files:
- app.py: Streamlit application
- requirements.txt: Python packages

RUN LOCALLY
1. Install Python.
2. Open a terminal in this folder.
3. Run: pip install -r requirements.txt
4. Set your Groq key as an environment variable named GROQ_API_KEY.
5. Run: streamlit run app.py

DEPLOY ON STREAMLIT COMMUNITY CLOUD
1. Upload app.py and requirements.txt to the root of your GitHub repository.
2. Open Streamlit Community Cloud and deploy the repository.
3. Set the main file path to app.py.
4. In the app's Settings / Secrets, add:
   GROQ_API_KEY = "your_real_groq_api_key"
5. Save and redeploy.

GUEST WORKSPACES
Each active Streamlit browser session gets a separate local SQLite database. No username or password is required. This is a lightweight guest-session approach, not a permanent account system. Data can be lost when the app restarts or a session ends and does not move between devices. Do not enter real patient information or sensitive health data. For a public production service, use a managed database and a stronger privacy/security design.

MEDICINE IMAGES
Pictures are public reference thumbnails found through Wikipedia search. They may not match the exact medicine brand, strength, or packaging. They are not proof of product identity.

VOICE
The app attempts Pakistani English/Urdu neural voices through Edge TTS and falls back to gTTS if that service is unavailable. Whisper transcription requires the Groq API key. External free services can have rate limits or outages.

SAFETY
MediTrack is an educational organizer and general information tool, not a medical device. It does not diagnose, prescribe, or calculate personal doses. Confirm medicine details with a pharmacist or qualified clinician.
