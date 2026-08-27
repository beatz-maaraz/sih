import sqlite3
import json
import os
import time

DATABASE_PATH = "voice_guard.db"

def init_db():
    """
    Initializes the SQLite database tables for biometrics enrollment and incident logging.
    """
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    # Create biometrics table (zero raw audio, stores only acoustic embedding vectors)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS biometrics (
        username TEXT PRIMARY KEY,
        embedding TEXT NOT NULL,
        created_at REAL NOT NULL
    )
    """)
    
    # Create incident log table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS incidents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        caller TEXT NOT NULL,
        verdict TEXT NOT NULL,
        risk_score REAL NOT NULL,
        speaker_verified INTEGER NOT NULL,
        speaker_score REAL NOT NULL,
        latency_ms REAL NOT NULL,
        timestamp REAL NOT NULL
    )
    """)
    
    conn.commit()
    conn.close()

class DatabaseManager:
    def __init__(self):
        init_db()

    def _get_connection(self):
        return sqlite3.connect(DATABASE_PATH)

    def enroll_user(self, username: str, embedding: list) -> bool:
        """
        Saves or updates a speaker's biometric embedding (normalized float list).
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            embedding_json = json.dumps([float(x) for x in embedding])
            cursor.execute(
                "INSERT OR REPLACE INTO biometrics (username, embedding, created_at) VALUES (?, ?, ?)",
                (username, embedding_json, time.time())
            )
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"[DB] Enrollment error: {e}")
            return False

    def get_user_embedding(self, username: str) -> list:
        """
        Retrieves the 26-dim voice embedding vector for a registered user.
        Returns None if user is not enrolled.
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT embedding FROM biometrics WHERE username = ?", (username,))
            row = cursor.fetchone()
            conn.close()
            if row:
                return json.loads(row[0])
            return None
        except Exception as e:
            print(f"[DB] Retrieval error: {e}")
            return None

    def log_incident(self, session_id: str, caller: str, verdict: str, 
                     risk_score: float, speaker_verified: bool, speaker_score: float, 
                     latency_ms: float) -> bool:
        """
        Logs a call verification event/incident report.
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO incidents 
                (session_id, caller, verdict, risk_score, speaker_verified, speaker_score, latency_ms, timestamp) 
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, caller, verdict, float(risk_score), 1 if speaker_verified else 0, 
                 float(speaker_score), float(latency_ms), time.time())
            )
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"[DB] Log incident error: {e}")
            return False

    def get_incidents(self, limit: int = 50) -> list:
        """
        Retrieves historical log reports for the forensics dashboard.
        """
        try:
            conn = self._get_connection()
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM incidents ORDER BY timestamp DESC LIMIT ?",
                (limit,)
            )
            rows = cursor.fetchall()
            conn.close()
            
            result = []
            for row in rows:
                result.append({
                    "id": row["id"],
                    "session_id": row["session_id"],
                    "caller": row["caller"],
                    "verdict": row["verdict"],
                    "risk_score": row["risk_score"],
                    "speaker_verified": bool(row["speaker_verified"]),
                    "speaker_score": row["speaker_score"],
                    "latency_ms": row["latency_ms"],
                    "timestamp": row["timestamp"]
                })
            return result
        except Exception as e:
            print(f"[DB] Fetch incidents error: {e}")
            return []

    def get_statistics(self) -> dict:
        """
        Aggregates security performance metrics for the dashboard's analytics view.
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # Total calls
            cursor.execute("SELECT COUNT(*) FROM incidents")
            total_calls = cursor.fetchone()[0]
            
            # Flagged (SUSPICIOUS or INTERCEPTED)
            cursor.execute("SELECT COUNT(*) FROM incidents WHERE verdict != 'CLEAN'")
            flagged_calls = cursor.fetchone()[0]
            
            # Intercepted
            cursor.execute("SELECT COUNT(*) FROM incidents WHERE verdict = 'INTERCEPTED'")
            intercepted_calls = cursor.fetchone()[0]
            
            # Average Latency
            cursor.execute("SELECT AVG(latency_ms) FROM incidents")
            avg_latency = cursor.fetchone()[0] or 0.0
            
            conn.close()
            
            return {
                "total_calls": total_calls,
                "flagged_calls": flagged_calls,
                "intercepted_calls": intercepted_calls,
                "avg_latency_ms": round(float(avg_latency), 2)
            }
        except Exception as e:
            print(f"[DB] Statistics aggregation error: {e}")
            return {
                "total_calls": 0,
                "flagged_calls": 0,
                "intercepted_calls": 0,
                "avg_latency_ms": 0.0
            }
