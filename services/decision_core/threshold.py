import time

class RiskPolicyEngine:
    """
    Evaluates raw artifact and biometric scores to manage session states,
    apply dynamic threshold policies, and smooth temporal scoring jitter.
    """
    def __init__(self, intercept_threshold: float = 0.80, challenge_threshold: float = 0.50, alpha: float = 0.4):
        self.intercept_threshold = intercept_threshold
        self.challenge_threshold = challenge_threshold
        self.alpha = alpha  # Smoothing factor for Exponential Moving Average (EMA)
        
        # In-memory session tracking: session_id -> state dict
        self.sessions = {}

    def get_session_state(self, session_id: str) -> dict:
        """
        Initializes or retrieves the state history of a call session.
        """
        if session_id not in self.sessions:
            self.sessions[session_id] = {
                "smoothed_risk": 0.0,
                "current_verdict": "CLEAN",  # CLEAN, SUSPICIOUS, INTERCEPTED
                "challenge_status": "INACTIVE",  # INACTIVE, PENDING, PASSED, FAILED
                "speaker_verified": True,
                "speaker_score": 1.0,
                "failures_count": 0,
                "creation_time": time.time(),
                "last_active": time.time()
            }
        return self.sessions[session_id]

    def update_session(self, session_id: str, raw_risk_score: float, speaker_verified: bool, speaker_score: float) -> dict:
        """
        Processes new frame scores, updates the smoothed risk level, and calculates the policy verdict.
        """
        state = self.get_session_state(session_id)
        state["last_active"] = time.time()
        
        # Exponential Moving Average smoothing
        old_risk = state["smoothed_risk"]
        smoothed = (self.alpha * raw_risk_score) + ((1.0 - self.alpha) * old_risk)
        state["smoothed_risk"] = round(float(smoothed), 3)
        
        # Apply policies
        # 1. If challenge is active, verdict is SUSPICIOUS/PENDING unless failed or passed
        if state["challenge_status"] == "PENDING":
            state["current_verdict"] = "SUSPICIOUS"
        elif state["challenge_status"] == "FAILED":
            state["current_verdict"] = "INTERCEPTED"
            state["smoothed_risk"] = max(state["smoothed_risk"], 0.85) # Escalate risk
        elif state["challenge_status"] == "PASSED":
            state["current_verdict"] = "CLEAN"
            # De-escalate smoothed risk score after verification success
            state["smoothed_risk"] = min(state["smoothed_risk"], 0.3)
        else:
            # Passive monitoring thresholds
            if state["smoothed_risk"] >= self.intercept_threshold:
                state["current_verdict"] = "INTERCEPTED"
            elif state["smoothed_risk"] >= self.challenge_threshold:
                state["current_verdict"] = "SUSPICIOUS"
                # Automatically trigger active challenge if not already done
                if state["challenge_status"] == "INACTIVE":
                    state["challenge_status"] = "PENDING"
            else:
                state["current_verdict"] = "CLEAN"
                
        # If speaker is unverified, flag warning condition but don't force intercept unless voice is synthetic
        state["speaker_verified"] = speaker_verified
        state["speaker_score"] = round(speaker_score, 3)
        
        return state

    def set_challenge_status(self, session_id: str, status: str):
        """
        Updates the active verification challenge state for a session.
        status can be: INACTIVE, PENDING, PASSED, FAILED
        """
        state = self.get_session_state(session_id)
        state["challenge_status"] = status
        
        # Force states based on status overrides
        if status == "PASSED":
            state["current_verdict"] = "CLEAN"
            state["smoothed_risk"] = 0.15
        elif status == "FAILED":
            state["current_verdict"] = "INTERCEPTED"
            state["smoothed_risk"] = 0.90
            
    def purge_session(self, session_id: str):
        """
        Clears session state from memory on call teardown.
        """
        if session_id in self.sessions:
            del self.sessions[session_id]
