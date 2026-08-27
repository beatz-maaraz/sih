import os
import time
import base64
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from services.api_gateway.db import DatabaseManager
from services.ingestion.buffer import SlidingAudioBuffer
from services.ingestion.vad import EnergyVAD
from services.ingestion.resampler import normalize_input_stream, bytes_to_float32_pcm
from services.inference.features import extract_speaker_embedding
from services.inference.classifier import VoiceEnsembleClassifier
from services.inference.xai import generate_spectrogram_xai
from services.decision_core.threshold import RiskPolicyEngine
from services.decision_core.challenge import ChallengeResponseManager
from services.decision_core.notifier import AlertNotifier

app = FastAPI(title="Voice Guard API Gateway", version="1.0.0")

# Enable CORS for development frontend hot-reloading
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Core singletons
db = DatabaseManager()
classifier = VoiceEnsembleClassifier()
policy_engine = RiskPolicyEngine()
challenge_manager = ChallengeResponseManager()
notifier = AlertNotifier()

class EnrollmentRequest(BaseModel):
    username: str
    audio_base64: str  # Base64 encoded WAV file

@app.get("/api/stats")
async def get_stats():
    """
    Returns security analytics metrics for the dashboard overview.
    """
    return db.get_statistics()

@app.get("/api/logs")
async def get_logs(limit: int = 50):
    """
    Fetches the list of recent call incident reports.
    """
    return db.get_incidents(limit=limit)

@app.post("/api/enroll")
async def enroll_speaker(username: str = Query(...), file: UploadFile = File(...)):
    """
    Enrolls a speaker biometric profile from an uploaded WAV audio file.
    Extracts the voice embedding vector and stores it in the database.
    """
    try:
        content = await file.read()
        # Decode and format audio to 16kHz float32
        audio = normalize_input_stream(content, orig_sr=44100, target_sr=16000, sample_width=2)
        if len(audio) < 16000 * 2:
            raise HTTPException(status_code=400, detail="Audio enrollment sample too short. Please speak for at least 2 seconds.")
            
        embedding = extract_speaker_embedding(audio, sr=16000)
        success = db.enroll_user(username, embedding.tolist())
        if not success:
            raise HTTPException(status_code=500, detail="Database save failed.")
        return {"status": "SUCCESS", "message": f"Biometric profile for '{username}' enrolled successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Active Challenge management routes
@app.post("/api/challenge/reset")
async def reset_challenge(session_id: str = Query(...)):
    """
    Resets verification challenge tracking status for a session.
    """
    policy_engine.set_challenge_status(session_id, "INACTIVE")
    return {"status": "SUCCESS"}

# In-memory challenge active time tracking
challenge_timers = {}

@app.websocket("/ws/stream")
async def stream_audio_endpoint(websocket: WebSocket, session_id: str = Query(...), caller: str = Query(...)):
    """
    WebSocket endpoint for low-latency in-call streaming audio analytics.
    Accepts raw binary PCM chunks and transmits structured security reports.
    """
    await notifier.connect(websocket)
    
    # Initialize session modules
    audio_buffer = SlidingAudioBuffer(sample_rate=16000, window_duration=1.0, step_duration=0.5)
    vad = EnergyVAD(sample_rate=16000, energy_threshold=0.005)
    
    # Fetch claimed user's biometric template for identity comparison
    enrolled_template = db.get_user_embedding(caller)
    if enrolled_template:
        enrolled_template = np.array(enrolled_template)
        
    print(f"[WS] Session '{session_id}' started for caller '{caller}'. Enrolled biometric exists: {enrolled_template is not None}")
    
    try:
        while True:
            # Receive data frame
            data = await websocket.receive()
            
            # 1. Handle string/text commands (e.g. state resets or client details)
            if "text" in data:
                # Parse text configuration frames if sent
                continue
                
            # 2. Process binary audio stream chunks
            if "bytes" in data:
                audio_bytes = data["bytes"]
                if not audio_bytes:
                    continue
                    
                # Normalize chunk: convert PCM (16kHz mono 16-bit default) to float32
                chunk = bytes_to_float32_pcm(audio_bytes, sample_width=2)
                audio_buffer.extend(chunk)
                
                # Check for sliding windows (1.0s chunks with 50% step overlap)
                has_processed = False
                while audio_buffer.has_next_window():
                    has_processed = True
                    start_time = time.time()
                    window = audio_buffer.get_next_window()
                    
                    # Run VAD check
                    vad_active = vad.is_speech(window)
                    
                    # Default values
                    raw_risk = 0.0
                    speaker_score = 0.5
                    speaker_verified = False
                    xai_data = None
                    verdict_state = policy_engine.get_session_state(session_id)
                    
                    if vad_active:
                        # 1. Evaluate synthetic deepfake spoof probability
                        raw_risk = classifier.predict_spoofing(window, sr=16000)
                        
                        # 2. Evaluate speaker identity match
                        if enrolled_template is not None:
                            speaker_verified, speaker_score = classifier.verify_speaker(window, enrolled_template, sr=16000)
                        else:
                            # If caller has not enrolled biometrics, default to verified to avoid red flags
                            speaker_verified = True
                            speaker_score = 1.0
                            
                        # 3. Update Policy Engine with smoothed metrics
                        verdict_state = policy_engine.update_session(
                            session_id, 
                            raw_risk_score=raw_risk, 
                            speaker_verified=speaker_verified, 
                            speaker_score=speaker_score
                        )
                        
                        # 4. Generate Explainable AI Spectrogram heatmap overlay
                        xai_data = generate_spectrogram_xai(window, sr=16000)
                    else:
                        # During silence: maintain smoothed risk but mark VAD as off
                        verdict_state = policy_engine.get_session_state(session_id)
                        
                    # Calculate latency
                    latency_ms = (time.time() - start_time) * 1000.0
                    
                    # Log incident when a risk state is flagged, or periodically
                    if vad_active and (verdict_state["smoothed_risk"] > 0.3 or time.time() - verdict_state["creation_time"] < 10):
                        db.log_incident(
                            session_id=session_id,
                            caller=caller,
                            verdict=verdict_state["current_verdict"],
                            risk_score=verdict_state["smoothed_risk"],
                            speaker_verified=verdict_state["speaker_verified"],
                            speaker_score=verdict_state["speaker_score"],
                            latency_ms=latency_ms
                        )
                        
                    # 5. Handle Active Challenge State Machine
                    challenge_code = ""
                    if verdict_state["challenge_status"] == "PENDING":
                        # If a challenge code was not generated yet for this session:
                        challenge_code = challenge_manager.get_expected(session_id)
                        if not challenge_code:
                            challenge_code = challenge_manager.generate_challenge(session_id)
                            challenge_timers[session_id] = time.time()
                            print(f"[Challenge] Created active challenge: '{challenge_code}' for session '{session_id}'")
                            
                        # If speech is active, feed window to validator to verify spoken code
                        if vad_active:
                            passed = challenge_manager.verify_response(session_id, window, sample_rate=16000)
                            if passed:
                                policy_engine.set_challenge_status(session_id, "PASSED")
                                verdict_state = policy_engine.get_session_state(session_id)
                                print(f"[Challenge] PASS for session '{session_id}'")
                            else:
                                # Timeout verification failure (e.g. 12 seconds elapsed without successful recognition)
                                elapsed = time.time() - challenge_timers.get(session_id, time.time())
                                if elapsed > 15.0:
                                    policy_engine.set_challenge_status(session_id, "FAILED")
                                    verdict_state = policy_engine.get_session_state(session_id)
                                    print(f"[Challenge] FAIL (Timeout) for session '{session_id}'")
                                    
                    # Compile response payload
                    response_payload = {
                        "event": "metrics",
                        "session_id": session_id,
                        "vad_active": vad_active,
                        "raw_risk": round(raw_risk, 3),
                        "smoothed_risk": verdict_state["smoothed_risk"],
                        "speaker_verified": verdict_state["speaker_verified"],
                        "speaker_score": verdict_state["speaker_score"],
                        "verdict": verdict_state["current_verdict"],
                        "challenge_status": verdict_state["challenge_status"],
                        "challenge_code": challenge_manager.get_expected(session_id),
                        "latency_ms": round(latency_ms, 2),
                        "xai": xai_data
                    }
                    
                    # Transmit reports back to dashboard client
                    await notifier.send_to_socket(websocket, response_payload)
                    
                if not has_processed:
                    # Send a buffering status packet back to prevent WebSocket client block
                    buffering_payload = {
                        "event": "metrics",
                        "session_id": session_id,
                        "vad_active": False,
                        "raw_risk": 0.0,
                        "smoothed_risk": policy_engine.get_session_state(session_id)["smoothed_risk"],
                        "speaker_verified": True,
                        "speaker_score": 1.0,
                        "verdict": policy_engine.get_session_state(session_id)["current_verdict"],
                        "challenge_status": policy_engine.get_session_state(session_id)["challenge_status"],
                        "challenge_code": challenge_manager.get_expected(session_id),
                        "latency_ms": 0.0,
                        "status": "buffering"
                    }
                    await notifier.send_to_socket(websocket, buffering_payload)
                    
    except WebSocketDisconnect:
        print(f"[WS] Session '{session_id}' disconnected.")
        # Perform cleanup
        policy_engine.purge_session(session_id)
        if session_id in challenge_timers:
            del challenge_timers[session_id]
        notifier.disconnect(websocket)
    except Exception as e:
        print(f"[WS] Error in streaming socket: {e}")
        policy_engine.purge_session(session_id)
        notifier.disconnect(websocket)

# Mount React static frontend files if compiled folder exists
# Allows the production build bundle to be hosted directly on port 8000
FRONTEND_BUILD_DIR = "client/admin-dashboard/dist"
if os.path.exists(FRONTEND_BUILD_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_BUILD_DIR, html=True), name="static")
