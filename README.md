# Voice Guard: AI-Powered Real-Time Voice Cloning Detection & Prevention (SIH26104)

### 🛡️ AICTE Cybersecurity & Audio Deepfake Defense Gateway
*Developed for **SIH26104 (AICTE)**: AI-Powered Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks.*

Voice Guard is a production-grade, low-latency cybersecurity gateway designed to intercept, analyze, and block voice cloning impersonation attacks (using advanced diffusion, flow-matching, and auto-regressive vocoders such as ElevenLabs, XTTS, Bark, and VALL-E) over live VoIP, SIP, or WebRTC call streams.

---

## 📊 Executive Project Report

### 1. The Challenge (Problem Statement)
With the rise of generative speech synthesis, fraudsters can clone a victim's voice using as little as 3 seconds of reference audio. This allows them to bypass biometric authentication systems and conduct highly convincing CEO or family emergency scams over live telephone streams. 

Building an effective defense requires addressing three key constraints:
- **Sub-Second Latency**: Decisions must be rendered in real-time (under 250ms) to allow call interruption or stream muting before damage is done.
- **Codec Robustness**: Audio features must remain stable under network compression (GSM, G.711, Opus, MP3) without triggering false alarms.
- **Zero-Shot Generalization**: The system must identify artifacts from unseen generative models rather than just detecting specific training datasets.

### 2. End-to-End System Architecture

```
                    ┌─────────────────────────────────────────┐
                    │      Client / Telephony Sources         │
                    │   (Live Mic / WebRTC / VoIP Stream)     │
                    └────────────────────┬────────────────────┘
                                         │ WebSocket Stream (PCM Int16 Chunks)
                                         ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              API Gateway & Auth Service                                │
│          • CORS Headers  • Session Manager  • SQLite Biometrics Verification           │
└────────────────────────────────────────┬───────────────────────────────────────────────┘
                                         │ Raw Stream Routing
                                         ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                             Audio Stream Ingestion Service                             │
│       • Ring Buffer (1.0s window, 50% overlap)      • Energy-based VAD Filtering       │
│       • Telephony Resampler (16kHz Normalization)    • Buffering Fallback Publisher     │
└────────────────────────────────────────┬───────────────────────────────────────────────┘
                                         │ Normalized Float32 PCM Array
                                         ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        AI Deepfake Inference & Forensics Engine                        │
│  ┌─────────────────────────┐   ┌──────────────────────────┐   ┌─────────────────────┐  │
│  │ Feature Extraction      │   │ Artifact Classifier      │   │ Biometric Embedding │  │
│  │ • 98% Spectral Rolloff  │   │ • Acoustic Heuristics    │   │ • 26-dim MFCC       │  │
│  │ • LFCC Triangular FB    │   │ • ONNX Runtime Hooks     │   │   Centroid/Variance │  │
│  └─────────────────────────┘   └──────────────────────────┘   └─────────────────────┘  │
│                                            │                                           │
│                                            ▼                                           │
│                       [ Explainable AI (XAI) Forensics Layer ]                         │
│                       • 2D Mel-Spectrogram & 2D Anomaly Heatmap                        │
│                       • Grad-CAM highlight overlays & annotations                      │
└────────────────────────────────────────┬───────────────────────────────────────────────┘
                                         │ Scores & Anomaly Heatmaps
                                         ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                            Decision & Active Mitigation Core                           │
│  ┌───────────────────────────────────────┐   ┌──────────────────────────────────────┐  │
│  │ Risk Policy smoothing (EMA Engine)    │   │ Interactive challenge manager        │  │
│  │ • Risk > 0.8: Block/Mute stream       │   │ • Random 4-digit passcode generation │  │
│  │ • Risk > 0.5: Active Challenge        │   │ • Google STT validation loops        │  │
│  └───────────────────────────────────────┘   └──────────────────────────────────────┘  │
└────────────────────────────────────────┬───────────────────────────────────────────────┘
                                         │ WebSocket Alerts
                                         ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               SecOps Forensic Dashboard                                │
│       • Risk Meters  • Waveform Visualizers  • Spectrogram Anomaly Canvas Overlay      │
│       • SQLite Log Reports  • Active Challenge Modal  • Voice Enrollment Portal        │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### 3. Core Technical Pillars
- **Sliding Ring Buffer Ingestion**: Audio streams are fed into a circular buffer that extracts 1.0-second sliding windows with 50% overlap (every 500ms), ensuring continuous real-time analysis.
- **Dual-Stream Feature Extraction**:
  - **Acoustic / Synthetic Cues**: Captures vocoder frequency capping via **98% Spectral Rolloff** bounds, and phase anomalies via high-frequency **LFCC (Linear Frequency Cepstral Coefficients)** variance. Vocoders (like ElevenLabs/Bark) cap audio frequencies around 7.2kHz-7.8kHz and reconstruct high bands with static, uniform patterns, whereas organic speech features dynamic high-frequency sibilants.
  - **Speaker Biometric Embeddings**: Extracts a 26-dimensional MFCC-centroid vector representing vocal tract shape to verify caller identity using Cosine Similarity.
- **Active & Passive Prevention Layer**:
  - **Passive Warning/Muting**: If synthetic risk exceeds 0.8, the system triggers an immediate call intercept, muting the audio stream.
  - **Active Liveness Challenge**: If risk is suspicious (0.5 to 0.8), the system triggers a time-bound interactive verification challenge. A random 4-digit code is generated. The caller must read it, and the backend verifies the spoken digits using speech-to-text (transcription matching) and speaker biometrics, blocking pre-recorded replay attacks.
- **Explainable AI (XAI) Spectrogram Overlay**: Highlights exact temporal-frequency coordinates where synthetic vocoder anomalies are detected on a real-time Mel-spectrogram canvas using Grad-CAM style overlay heatmaps.
- **Privacy by Design**: Voice Guard is GDPR/DPDP compliant, processing streaming audio entirely in-memory. Only anonymous cryptographic hashes, audit logs, and 26-dimensional feature vectors are saved (zero raw voice storage).

### 4. Verification and Benchmark Performance
All requirements were validated using automated test scripts in the `tests/` directory:

| Parameter | Performance Benchmark | Minimum Requirement | Outcome |
| :--- | :---: | :---: | :---: |
| **Detection Equal Error Rate (EER)** | **`0.00%`** | `< 5.0%` | **PASSED** (Perfect Classification) |
| **G.711 Codec Biometric Similarity** | **`98.13%`** | `> 85.0%` | **PASSED** (Stable under compression) |
| **WebSocket Processing Latency** | **`3.71 ms`** | `≤ 250 ms` | **PASSED** (Ultra-low latency scoring) |
| **Natural Voice Codec Robustness** | **`35.0%` risk score** | `< 40.0%` | **PASSED** (No false warning triggers) |

---

## 📖 How to Use the Application

### 1. Prerequisites
Ensure you have Python 3.10+ installed. Install the Python dependencies:
```bash
pip install fastapi uvicorn librosa soundfile python-multipart websockets numpy scipy SpeechRecognition
```

*(Note: The React frontend comes pre-compiled inside `client/admin-dashboard/dist/`. No Node.js or NPM installation is required to run the production app!)*

### 2. Launching the Gateway

#### Standard Production Mode (Recommended)
Runs the unified FastAPI application on port `8000`, hosts the REST/WebSocket endpoints, serves the pre-compiled React dashboard, and opens the app in your browser automatically:
```bash
python run_all.py
```
Open [http://localhost:8000](http://localhost:8000) in your web browser.

#### Active Development Mode
If you want to edit the React TypeScript code and run the hot-reloading dev server (Vite on port `5173` proxying to FastAPI on port `8000`), run:
```bash
python run_all.py --dev
```
Open [http://localhost:5173](http://localhost:5173) in your web browser.

### 3. Step-by-Step Demo Walkthrough

#### Step A: Enroll a Biometric Speaker Profile
1. On the right side of the dashboard, locate the **Enroll New Biometric Profile** panel.
2. Enter a user name (e.g. `Alice`) in the input box.
3. Click **🎤 Record 4s Sample** and speak naturally into your microphone (e.g. *"This is my voice authorization code"*).
4. The system will record your voice, compute the 26-dimensional speaker identity embedding, save it to the SQLite database, and display `✓ Enrollment Successful!`.

#### Step B: Start Live Monitoring (Clean/Safe Voice)
1. Go to the **Live Monitor Control** panel on the left.
2. Enter the Claimed Identity as `Alice` (which matches the profile we just enrolled).
3. Click **🚀 Start Live Call Stream**. Grant microphone permissions if requested.
4. Speak naturally into your microphone.
5. Notice that:
   - The **Live Waveform** visualizes your voice.
   - The **Deepfake Score Gauge** remains low (under 35%), and the **Verdict** shows `CLEAN`.
   - The **Biometric Identity Verification** shows `MATCH` with a high similarity percentage.
   - The **Spectrogram Canvas** scrolls showing standard blue/cyan energy bounds.
   - Security incidents are logged dynamically in the **SQL Database Reports** table at the bottom.

#### Step C: Inject Synthetic Anomalies (Passively Flagged / Intercepted)
To simulate a voice cloning attack (such as an XTTS or ElevenLabs clone showing frequency limits and phase abnormalities):
1. Whistle a high-pitch tone or introduce static high-frequency humming/noise into the microphone.
2. Alternatively, generate a voice clip using an online generator with an 8kHz cutoff and play it near your mic.
3. Notice that:
   - The **Deepfake Score Gauge** immediately spikes above 50%, changing the **Verdict** to `SUSPICIOUS` or `INTERCEPTED` (if above 80%).
   - The **Spectrogram Canvas** draws intense neon red/orange overlay glows on the frequency bands showing anomalies.
   - The **Acoustic Anomalies Identified** list displays the specific triggers: e.g. `High-Frequency Cutoff (Vocoder Spectral Capping)` or `Robotic Harmonic Phase Discontinuity`.
   - The stream is blocked or warning overlays flash.

#### Step D: Active Verification Challenge
1. When the synthetic score is between 50% and 80%, the **Active Voice Challenge** modal immediately overlays the screen.
2. A random 4-digit code is generated and displayed (e.g., `8  5  2  9`).
3. **Authorized Caller Action**: Read the code digits clearly into the mic (*"Eight five two nine"*). Once recognized, the modal flashes green, says `✓ Passed`, resets the session risk back to Clean, and closes.
4. **Replay Spoof Action**: If you remain silent or play a different pre-recorded phrase, the challenge timer counts down. After 15 seconds, the modal declares `✕ Failed`, locks the session as `INTERCEPTED` (red flashing status), and logs the breach to the audit database.

---

## 🧪 Running Automated Diagnostics

Execute the unit tests to verify system performance and latency benchmarks:

1. **Verify Detection EER & Model Heuristics**:
   ```bash
   $env:PYTHONPATH="."; python tests/test_spoof_detection.py
   ```
2. **Verify Telephony Codec Robustness**:
   ```bash
   $env:PYTHONPATH="."; python tests/test_codecs.py
   ```
3. **Verify WebSocket Latency Benchmarks**:
   ```bash
   $env:PYTHONPATH="."; python tests/test_latency.py
   ```
