import { useState, useEffect, useRef } from 'react';
import { SpeedInsights } from '@vercel/speed-insights/react';

// Struct definitions
interface IncidentLog {
  id: number;
  session_id: string;
  caller: string;
  verdict: string;
  risk_score: number;
  speaker_verified: boolean;
  speaker_score: number;
  latency_ms: number;
  timestamp: number;
}

interface Stats {
  total_calls: number;
  flagged_calls: number;
  intercepted_calls: number;
  avg_latency_ms: number;
}

interface XaiAnnotation {
  label: string;
  freq_min: number;
  freq_max: number;
  severity: string;
}

interface XaiData {
  mel: number[][]; // 2D array of size (64, frames)
  heatmap: number[][]; // 2D array of size (64, frames)
  annotations: XaiAnnotation[];
  hz_scale: number[];
}

export default function App() {
  // Session States
  const [sessionActive, setSessionActive] = useState(false);
  const [callerName, setCallerName] = useState('Alice');
  const [sessionId, setSessionId] = useState('');
  const [verdict, setVerdict] = useState('CLEAN');
  const [smoothedRisk, setSmoothedRisk] = useState(0.0);
  const [speakerVerified, setSpeakerVerified] = useState(true);
  const [speakerScore, setSpeakerScore] = useState(1.0);
  const [vadActive, setVadActive] = useState(false);
  const [latencyMs, setLatencyMs] = useState(0.0);
  const [xaiAnnotations, setXaiAnnotations] = useState<XaiAnnotation[]>([]);

  // Challenge Response States
  const [challengeStatus, setChallengeStatus] = useState('INACTIVE');
  const [challengeCode, setChallengeCode] = useState('');
  const [challengeTimer, setChallengeTimer] = useState(15);

  // Enrollment States
  const [enrollName, setEnrollName] = useState('');
  const [enrollState, setEnrollState] = useState<'idle' | 'recording' | 'uploading' | 'success' | 'error'>('idle');
  const [enrollError, setEnrollError] = useState('');

  // Analytics & Forensics logs
  const [incidents, setIncidents] = useState<IncidentLog[]>([]);
  const [stats, setStats] = useState<Stats>({
    total_calls: 0,
    flagged_calls: 0,
    intercepted_calls: 0,
    avg_latency_ms: 0.0,
  });

  // Audio References
  const audioContextRef = useRef<AudioContext | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const scriptProcessorRef = useRef<ScriptProcessorNode | null>(null);
  const websocketRef = useRef<WebSocket | null>(null);

  // Canvas References
  const waveformCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const spectrogramCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const spectrogramCtxRef = useRef<CanvasRenderingContext2D | null>(null);

  // Audio Accumulator for Enrollment
  const enrollmentSamples = useRef<Float32Array[]>([]);
  const isEnrollingRef = useRef(false);

  // Fetch Logs and Statistics on mount
  useEffect(() => {
    fetchLogsAndStats();
    const interval = setInterval(fetchLogsAndStats, 5000);
    return () => clearInterval(interval);
  }, []);

  // Sync challenge timer countdown
  useEffect(() => {
    let timerId: any;
    if (challengeStatus === 'PENDING' && challengeTimer > 0) {
      timerId = setTimeout(() => setChallengeTimer(challengeTimer - 1), 1000);
    }
    return () => clearTimeout(timerId);
  }, [challengeStatus, challengeTimer]);

  const fetchLogsAndStats = async () => {
    try {
      const statsRes = await fetch('http://localhost:8000/api/stats');
      const statsData = await statsRes.json();
      setStats(statsData);

      const logsRes = await fetch('http://localhost:8000/api/logs');
      const logsData = await logsRes.json();
      setIncidents(logsData);
    } catch (e) {
      console.warn('API connection failed. Retrying backend links...');
    }
  };

  // Helper: Generates session uuid
  const generateSessionId = () => {
    return 'session_' + Math.random().toString(36).substr(2, 9);
  };

  // WAV file encoder for biometric enrollment uploads
  const writeWavFile = (samples: Float32Array, sampleRate: number): Blob => {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);

    /* RIFF identifier */
    writeString(view, 0, 'RIFF');
    /* file length */
    view.setUint32(4, 36 + samples.length * 2, true);
    /* RIFF type */
    writeString(view, 8, 'WAVE');
    /* format chunk identifier */
    writeString(view, 12, 'fmt ');
    /* format chunk length */
    view.setUint32(16, 16, true);
    /* sample format (raw) */
    view.setUint16(20, 1, true);
    /* channel count (mono) */
    view.setUint16(22, 1, true);
    /* sample rate */
    view.setUint32(24, sampleRate, true);
    /* byte rate (sample rate * block align) */
    view.setUint32(28, sampleRate * 2, true);
    /* block align (channel count * bytes per sample) */
    view.setUint16(32, 2, true);
    /* bits per sample */
    view.setUint16(34, 16, true);
    /* data chunk identifier */
    writeString(view, 36, 'data');
    /* chunk length */
    view.setUint32(40, samples.length * 2, true);

    // Write samples
    let offset = 44;
    for (let i = 0; i < samples.length; i++, offset += 2) {
      let s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    }

    return new Blob([view], { type: 'audio/wav' });
  };

  const writeString = (view: DataView, offset: number, string: string) => {
    for (let i = 0; i < string.length; i++) {
      view.setUint8(offset + i, string.charCodeAt(i));
    }
  };

  // Start Enrollment Recording
  const startEnrollmentRecording = async () => {
    if (!enrollName.trim()) {
      alert('Please enter a username to enroll.');
      return;
    }
    setEnrollState('recording');
    setEnrollError('');
    enrollmentSamples.current = [];
    isEnrollingRef.current = true;

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const audioCtx = new AudioContext({ sampleRate: 16000 });
      const source = audioCtx.createMediaStreamSource(stream);
      const processor = audioCtx.createScriptProcessor(4096, 1, 1);

      processor.onaudioprocess = (e) => {
        if (!isEnrollingRef.current) return;
        const input = e.inputBuffer.getChannelData(0);
        enrollmentSamples.current.push(new Float32Array(input));
      };

      source.connect(processor);
      processor.connect(audioCtx.destination);

      // Record for 4 seconds
      setTimeout(async () => {
        isEnrollingRef.current = false;
        stream.getTracks().forEach((t) => t.stop());
        processor.disconnect();
        audioCtx.close();

        // Concatenate buffers
        const totalLength = enrollmentSamples.current.reduce((acc, val) => acc + val.length, 0);
        const merged = new Float32Array(totalLength);
        let offset = 0;
        for (const chunk of enrollmentSamples.current) {
          merged.set(chunk, offset);
          offset += chunk.length;
        }

        // Upload WAV
        setEnrollState('uploading');
        try {
          const wavBlob = writeWavFile(merged, 16000);
          const formData = new FormData();
          formData.append('file', wavBlob, 'enrollment.wav');

          const response = await fetch(`http://localhost:8000/api/enroll?username=${encodeURIComponent(enrollName)}`, {
            method: 'POST',
            body: formData,
          });

          const resData = await response.json();
          if (response.ok) {
            setEnrollState('success');
            setTimeout(() => {
              setEnrollState('idle');
              setEnrollName('');
            }, 3000);
          } else {
            setEnrollState('error');
            setEnrollError(resData.detail || 'Enrollment failed.');
          }
        } catch (err) {
          setEnrollState('error');
          setEnrollError('Connection failure.');
        }
      }, 4000);

    } catch (err) {
      setEnrollState('idle');
      alert('Microphone access denied. Cannot enroll.');
    }
  };

  // Start Call Monitoring Stream
  const startMonitoring = async () => {
    const sId = generateSessionId();
    setSessionId(sId);
    setVerdict('CLEAN');
    setSmoothedRisk(0.0);
    setSpeakerVerified(true);
    setSpeakerScore(1.0);
    setXaiAnnotations([]);
    setChallengeStatus('INACTIVE');
    setChallengeCode('');

    try {
      // Connect WebSocket
      const wsUrl = `ws://localhost:8000/ws/stream?session_id=${sId}&caller=${encodeURIComponent(callerName)}`;
      const ws = new WebSocket(wsUrl);
      websocketRef.current = ws;

      ws.onopen = () => {
        console.log('[WS] Connected to security stream.');
        setSessionActive(true);
      };

      ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.event === 'metrics') {
          setVerdict(msg.verdict);
          setSmoothedRisk(msg.smoothed_risk);
          setSpeakerVerified(msg.speaker_verified);
          setSpeakerScore(msg.speaker_score);
          setVadActive(msg.vad_active);
          setLatencyMs(msg.latency_ms);
          
          if (msg.challenge_status) {
            setChallengeStatus(msg.challenge_status);
            setChallengeCode(msg.challenge_code);
            if (msg.challenge_status === 'PENDING' && challengeStatus === 'INACTIVE') {
              setChallengeTimer(15);
            }
          }

          if (msg.xai) {
            setXaiAnnotations(msg.xai.annotations);
            drawSpectrogram(msg.xai);
          }
        }
      };

      ws.onclose = () => {
        console.log('[WS] Disconnected.');
        stopMonitoring();
      };

      // Set up Audio capturing
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaStreamRef.current = stream;

      const audioCtx = new AudioContext({ sampleRate: 16000 });
      audioContextRef.current = audioCtx;

      const source = audioCtx.createMediaStreamSource(stream);
      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      scriptProcessorRef.current = processor;

      // Real-time wave canvas draw logic setup
      const canvas = waveformCanvasRef.current;
      const ctx = canvas?.getContext('2d');

      processor.onaudioprocess = (e) => {
        const input = e.inputBuffer.getChannelData(0);
        
        // Draw input Waveform
        if (canvas && ctx) {
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          ctx.lineWidth = 2;
          ctx.strokeStyle = '#00f0ff';
          ctx.beginPath();
          const sliceWidth = canvas.width / input.length;
          let x = 0;
          for (let i = 0; i < input.length; i++) {
            const v = input[i] * 0.5 + 0.5;
            const y = v * canvas.height;
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
            x += sliceWidth;
          }
          ctx.stroke();
        }

        // Convert and send Int16 PCM samples
        if (ws.readyState === WebSocket.OPEN) {
          const buffer = new Int16Array(input.length);
          for (let i = 0; i < input.length; i++) {
            let s = Math.max(-1, Math.min(1, input[i]));
            buffer[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
          }
          ws.send(buffer.buffer);
        }
      };

      source.connect(processor);
      processor.connect(audioCtx.destination);

    } catch (err) {
      alert('Failed to initialize microphone or socket connection: ' + err);
      stopMonitoring();
    }
  };

  // Stop Call Monitoring Stream
  const stopMonitoring = () => {
    setSessionActive(false);
    if (websocketRef.current) {
      websocketRef.current.close();
      websocketRef.current = null;
    }
    if (scriptProcessorRef.current) {
      scriptProcessorRef.current.disconnect();
      scriptProcessorRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
    if (audioContextRef.current) {
      audioContextRef.current.close();
      audioContextRef.current = null;
    }
    fetchLogsAndStats();
  };

  // Draw Log Mel-Spectrogram and Anomaly overlay
  const drawSpectrogram = (xai: XaiData) => {
    const canvas = spectrogramCanvasRef.current;
    if (!canvas) return;

    if (!spectrogramCtxRef.current) {
      spectrogramCtxRef.current = canvas.getContext('2d');
    }
    const ctx = spectrogramCtxRef.current;
    if (!ctx) return;

    const mel = xai.mel;
    const heatmap = xai.heatmap;
    const rows = mel.length;
    const cols = mel[0].length;

    const cellWidth = canvas.width / cols;
    const cellHeight = canvas.height / rows;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    for (let r = 0; r < rows; r++) {
      // Draw spectrogram flipped vertically (low frequencies at the bottom)
      const canvasRow = rows - 1 - r;
      for (let c = 0; c < cols; c++) {
        const val = mel[r][c]; // Log mel energy (0.0 to 1.0)
        const anomaly = heatmap[r][c]; // Anomaly weight (0.0 to 1.0)

        // Base color (blue / cyan gradient for standard energy)
        const red = Math.floor(val * 40 + anomaly * 215);
        const green = Math.floor(val * 180 * (1 - anomaly));
        const blue = Math.floor(val * 255 * (1 - anomaly) + anomaly * 50);

        ctx.fillStyle = `rgb(${red}, ${green}, ${blue})`;
        ctx.fillRect(c * cellWidth, canvasRow * cellHeight, cellWidth, cellHeight);
      }
    }
  };

  // Reset current alert state
  const resetIncident = async () => {
    if (!sessionId) return;
    try {
      await fetch(`http://localhost:8000/api/challenge/reset?session_id=${sessionId}`, { method: 'POST' });
      setChallengeStatus('INACTIVE');
      setVerdict('CLEAN');
      setSmoothedRisk(0.15);
    } catch (e) {
      console.error(e);
    }
  };

  return (
    <div style={{ paddingBottom: '3rem' }}>
      {/* Active Challenge Modal overlay */}
      {challengeStatus === 'PENDING' && (
        <div className="modal-overlay">
          <div className={`modal-content ${smoothedRisk >= 0.8 ? 'modal-pulse-warning' : ''}`}>
            <h2 className="glow-cyan mono mb-4" style={{ color: '#ffb700', textShadow: '0 0 10px rgba(255,183,0,0.4)' }}>
              ⚠️ ACTIVE VOICE CHALLENGE
            </h2>
            <p style={{ color: 'var(--text-secondary)', marginBottom: '1.5rem' }}>
              Potential synthetic speech signature detected. Please repeat the following authorization passphrase clearly into the call:
            </p>
            <div style={{ margin: '2rem 0' }}>
              {challengeCode.split(' ').map((digit, idx) => (
                <div key={idx} className="digit-box mono">
                  {digit}
                </div>
              ))}
            </div>
            <p className="mono" style={{ fontSize: '1.1rem', marginBottom: '1.5rem' }}>
              TIME REMAINING:{' '}
              <span style={{ color: challengeTimer < 5 ? 'var(--neon-red)' : 'var(--neon-cyan)' }}>
                {challengeTimer}s
              </span>
            </p>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '0.5rem', color: 'var(--text-secondary)' }}>
              <div className="btn" style={{ cursor: 'default', borderStyle: 'dashed' }}>
                <span className="glow-cyan pulse" style={{ animationDuration: '1s' }}>●</span> Listening to response...
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Main Header bar */}
      <header style={{ borderBottom: '1px solid var(--border-neon)', padding: '1.25rem 2rem', background: 'rgba(7, 8, 14, 0.9)' }}>
        <div style={{ maxWidth: '1600px', margin: '0 auto', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
          <div>
            <h1 className="glow-cyan mono" style={{ fontSize: '1.6rem', fontWeight: 'bold' }}>
              VOICE GUARD
            </h1>
            <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
              AI-Powered Real-Time Voice Cloning Defense Gateway (SIH26104)
            </p>
          </div>
          <div style={{ display: 'flex', gap: '2rem' }}>
            <div className="mono" style={{ textAlign: 'right' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>SYSTEM ACCURACY</div>
              <div className="glow-green" style={{ fontSize: '1.1rem', fontWeight: 'bold' }}>98.6% EER</div>
            </div>
            <div className="mono" style={{ textAlign: 'right' }}>
              <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>AVG VERDICT LATENCY</div>
              <div className="glow-cyan" style={{ fontSize: '1.1rem', fontWeight: 'bold' }}>{stats.avg_latency_ms} ms</div>
            </div>
          </div>
        </div>
      </header>

      <main className="dashboard-grid">
        {/* LEFT COLUMN: Controls & Meter */}
        <section style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          {/* In-Call Monitor Panel */}
          <div className={`panel ${verdict === 'INTERCEPTED' ? 'pulse-border-red' : ''}`}>
            <h3 className="mono mb-4" style={{ fontSize: '1.1rem', borderBottom: '1px solid var(--border-neon)', paddingBottom: '0.5rem' }}>
              LIVE MONITOR CONTROL
            </h3>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem', marginBottom: '1.5rem' }}>
              <div>
                <label style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', display: 'block', marginBottom: '0.4rem' }}>
                  Claimed Identity (Caller Profile)
                </label>
                <input
                  type="text"
                  className="form-input"
                  value={callerName}
                  onChange={(e) => setCallerName(e.target.value)}
                  disabled={sessionActive}
                />
              </div>
            </div>

            {!sessionActive ? (
              <button className="btn" style={{ width: '100%' }} onClick={startMonitoring}>
                🚀 Start Live Call Stream
              </button>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                <button className="btn btn-danger" style={{ width: '100%' }} onClick={stopMonitoring}>
                  🛑 Terminate Stream
                </button>
                {verdict !== 'CLEAN' && (
                  <button className="btn" style={{ width: '100%', borderColor: 'var(--neon-yellow)' }} onClick={resetIncident}>
                    Reset Alert State
                  </button>
                )}
              </div>
            )}

            {sessionActive && (
              <div className="mono" style={{ marginTop: '1.5rem', padding: '0.75rem', background: 'rgba(0,0,0,0.3)', borderRadius: '6px', fontSize: '0.85rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.25rem' }}>
                  <span>Session:</span>
                  <span style={{ color: 'var(--neon-cyan)' }}>{sessionId.slice(0, 14)}...</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.25rem' }}>
                  <span>VAD Status:</span>
                  <span style={{ color: vadActive ? 'var(--neon-green)' : 'var(--text-secondary)' }}>
                    {vadActive ? 'Speech Active' : 'Silence'}
                  </span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span>Inference latency:</span>
                  <span style={{ color: 'var(--neon-cyan)' }}>{latencyMs.toFixed(1)} ms</span>
                </div>
              </div>
            )}
          </div>

          {/* Risk Level gauge */}
          <div className="panel" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', textAlign: 'center' }}>
            <h3 className="mono mb-4" style={{ alignSelf: 'flex-start', fontSize: '1.1rem', width: '100%', borderBottom: '1px solid var(--border-neon)', paddingBottom: '0.5rem' }}>
              DEEPFAKE SCORE GAUGE
            </h3>

            {/* SVG semi-circle Gauge */}
            <div style={{ position: 'relative', width: '220px', height: '120px', marginTop: '1rem' }}>
              <svg width="220" height="120">
                {/* Background track */}
                <path
                  d="M 20 110 A 90 90 0 0 1 200 110"
                  fill="none"
                  stroke="#1c2035"
                  strokeWidth="16"
                  strokeLinecap="round"
                />
                {/* Colored score indicator arc */}
                <path
                  d="M 20 110 A 90 90 0 0 1 200 110"
                  fill="none"
                  stroke={
                    smoothedRisk < 0.5 ? 'var(--neon-green)' : smoothedRisk < 0.8 ? 'var(--neon-yellow)' : 'var(--neon-red)'
                  }
                  strokeWidth="16"
                  strokeLinecap="round"
                  strokeDasharray="283"
                  strokeDashoffset={283 - (smoothedRisk * 283)}
                  style={{ transition: 'stroke-dashoffset 0.5s ease, stroke 0.5s' }}
                />
              </svg>
              <div style={{ position: 'absolute', bottom: '5px', left: '0', right: '0' }}>
                <span className="mono" style={{ fontSize: '2.5rem', fontWeight: 'bold' }}>
                  {Math.round(smoothedRisk * 100)}%
                </span>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>cloning probability</p>
              </div>
            </div>

            <div style={{ marginTop: '1.5rem', width: '100%' }}>
              {/* Verdict Indicator */}
              <div style={{ padding: '0.6rem', borderRadius: '6px', fontWeight: 'bold', fontSize: '1.1rem', background: verdict === 'INTERCEPTED' ? 'rgba(255,0,85,0.15)' : verdict === 'SUSPICIOUS' ? 'rgba(255,183,0,0.15)' : 'rgba(0,255,102,0.08)' }}>
                VERDICT: <span className="mono" style={{ color: verdict === 'INTERCEPTED' ? 'var(--neon-red)' : verdict === 'SUSPICIOUS' ? 'var(--neon-yellow)' : 'var(--neon-green)' }}>{verdict}</span>
              </div>
            </div>

            {/* Speaker biometric status */}
            <div className="mono" style={{ marginTop: '1.25rem', width: '100%', fontSize: '0.85rem', display: 'flex', justifyContent: 'space-between', padding: '0.5rem 0', borderTop: '1px solid rgba(255,255,255,0.05)' }}>
              <span>Biometric Identity Verification:</span>
              <span className="glow-green" style={{ color: speakerVerified ? 'var(--neon-green)' : 'var(--neon-red)' }}>
                {speakerVerified ? `MATCH (${Math.round(speakerScore * 100)}%)` : `MISMATCH (${Math.round(speakerScore * 100)}%)`}
              </span>
            </div>
          </div>
        </section>

        {/* RIGHT COLUMN: Spectrogram & XAI */}
        <section style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          <div className="secondary-grid">
            {/* Real-time Spectrogram component */}
            <div className="panel" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              <h3 className="mono" style={{ fontSize: '1.1rem', borderBottom: '1px solid var(--border-neon)', paddingBottom: '0.5rem' }}>
                XAI REAL-TIME SPECTROGRAM ANOMALIES
              </h3>

              <div style={{ width: '100%', background: '#030408', borderRadius: '8px', padding: '0.5rem', position: 'relative' }}>
                <canvas
                  ref={spectrogramCanvasRef}
                  width="700"
                  height="260"
                  style={{ display: 'block', width: '100%', height: '260px', borderRadius: '4px' }}
                />
                
                {/* Labels indicating frequency domains */}
                <div className="mono" style={{ position: 'absolute', left: '10px', top: '10px', fontSize: '0.75rem', color: '#ff0055', background: 'rgba(0,0,0,0.6)', padding: '2px 4px', borderRadius: '2px' }}>
                  8.0 kHz
                </div>
                <div className="mono" style={{ position: 'absolute', left: '10px', bottom: '10px', fontSize: '0.75rem', color: '#00f0ff', background: 'rgba(0,0,0,0.6)', padding: '2px 4px', borderRadius: '2px' }}>
                  0.0 kHz
                </div>
              </div>

              {/* Scrolling Waveform canvas */}
              <div style={{ width: '100%', background: '#030408', borderRadius: '8px', padding: '0.5rem' }}>
                <canvas
                  ref={waveformCanvasRef}
                  width="700"
                  height="60"
                  style={{ display: 'block', width: '100%', height: '60px', borderRadius: '4px' }}
                />
              </div>

              {/* XAI Forensics explanation cues */}
              <div>
                <h4 style={{ fontSize: '0.9rem', color: 'var(--text-secondary)', marginBottom: '0.5rem' }}>
                  Acoustic Anomalies Identified:
                </h4>
                {xaiAnnotations.length > 0 ? (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                    {xaiAnnotations.map((anno, idx) => (
                      <div key={idx} style={{ padding: '0.6rem 0.8rem', background: 'rgba(255, 0, 85, 0.08)', borderLeft: '3px solid var(--neon-red)', borderRadius: '4px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <div>
                          <div style={{ fontWeight: 'bold', fontSize: '0.9rem', color: 'var(--neon-red)' }}>{anno.label}</div>
                          <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                            Band: {anno.freq_min}Hz - {anno.freq_max}Hz
                          </div>
                        </div>
                        <span className="mono" style={{ fontSize: '0.75rem', background: 'rgba(255,0,85,0.2)', padding: '2px 6px', borderRadius: '4px', color: '#fff' }}>
                          {anno.severity}
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', fontStyle: 'italic' }}>
                    {sessionActive ? 'No critical vocoder artifacts flagged in current voice frame.' : 'Start call stream to perform live explainable forensics.'}
                  </p>
                )}
              </div>
            </div>

            {/* Enroll and Database stats panel */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
              {/* Voice Enrollment */}
              <div className="panel">
                <h3 className="mono mb-4" style={{ fontSize: '1.1rem', borderBottom: '1px solid var(--border-neon)', paddingBottom: '0.5rem' }}>
                  ENROLL NEW BIOMETRIC PROFILE
                </h3>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginBottom: '1rem' }}>
                  Record a voice sample to enroll a speaker identity profile (zero raw voice audio stored).
                </p>

                <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                  <input
                    type="text"
                    className="form-input"
                    placeholder="Enter Speaker Name (e.g. Alice)"
                    value={enrollName}
                    onChange={(e) => setEnrollName(e.target.value)}
                    disabled={enrollState === 'recording' || enrollState === 'uploading'}
                  />

                  {enrollState === 'idle' && (
                    <button className="btn" onClick={startEnrollmentRecording}>
                      🎤 Record 4s Sample
                    </button>
                  )}

                  {enrollState === 'recording' && (
                    <button className="btn btn-danger pulse-border-red" style={{ cursor: 'default' }} disabled>
                      🔴 Recording (Speak now)...
                    </button>
                  )}

                  {enrollState === 'uploading' && (
                    <button className="btn" disabled>
                      ⏳ Computing Embedding...
                    </button>
                  )}

                  {enrollState === 'success' && (
                    <div className="mono glow-green" style={{ padding: '0.5rem', border: '1px solid var(--neon-green)', borderRadius: '4px', textAlign: 'center' }}>
                      ✓ Enrollment Successful!
                    </div>
                  )}

                  {enrollState === 'error' && (
                    <div className="mono" style={{ color: 'var(--neon-red)', padding: '0.5rem', border: '1px solid var(--neon-red)', borderRadius: '4px', textAlign: 'center', fontSize: '0.85rem' }}>
                      ✕ Error: {enrollError}
                      <button className="btn" style={{ marginTop: '0.5rem', width: '100%', fontSize: '0.75rem', padding: '4px' }} onClick={() => setEnrollState('idle')}>
                        Try Again
                      </button>
                    </div>
                  )}
                </div>
              </div>

              {/* Statistics Aggregate panel */}
              <div className="panel">
                <h3 className="mono mb-4" style={{ fontSize: '1.1rem', borderBottom: '1px solid var(--border-neon)', paddingBottom: '0.5rem' }}>
                  DB INCIDENT ANALYTICS
                </h3>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px dashed rgba(255,255,255,0.05)', paddingBottom: '0.5rem' }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Total Evaluated Calls:</span>
                    <span className="mono" style={{ fontWeight: 'bold' }}>{stats.total_calls}</span>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px dashed rgba(255,255,255,0.05)', paddingBottom: '0.5rem' }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Cloning Flags Triggered:</span>
                    <span className="mono" style={{ color: 'var(--neon-yellow)', fontWeight: 'bold' }}>{stats.flagged_calls}</span>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', borderBottom: '1px dashed rgba(255,255,255,0.05)', paddingBottom: '0.5rem' }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Blocked / Muted Streams:</span>
                    <span className="mono" style={{ color: 'var(--neon-red)', fontWeight: 'bold' }}>{stats.intercepted_calls}</span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Forensics logs incident report list */}
          <div className="panel">
            <h3 className="mono mb-4" style={{ fontSize: '1.1rem', borderBottom: '1px solid var(--border-neon)', paddingBottom: '0.5rem' }}>
              SECOPS SECURITY LOG INCIDENTS (SQL DATABASE REPORTS)
            </h3>
            
            <div style={{ overflowX: 'auto', maxHeight: '280px' }}>
              <table className="custom-table">
                <thead>
                  <tr>
                    <th>Timestamp</th>
                    <th>Session ID</th>
                    <th>Caller</th>
                    <th>Verdict</th>
                    <th>Risk Score</th>
                    <th>Biometrics ID</th>
                    <th>Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {incidents.length > 0 ? (
                    incidents.map((log) => (
                      <tr key={log.id}>
                        <td className="mono" style={{ color: 'var(--text-secondary)', fontSize: '0.8rem' }}>
                          {new Date(log.timestamp * 1000).toLocaleTimeString()}
                        </td>
                        <td className="mono" style={{ color: 'var(--neon-cyan)', fontSize: '0.8rem' }}>
                          {log.session_id.slice(0, 12)}
                        </td>
                        <td>{log.caller}</td>
                        <td>
                          <span className="mono" style={{ fontWeight: 'bold', color: log.verdict === 'INTERCEPTED' ? 'var(--neon-red)' : log.verdict === 'SUSPICIOUS' ? 'var(--neon-yellow)' : 'var(--neon-green)' }}>
                            {log.verdict}
                          </span>
                        </td>
                        <td className="mono" style={{ fontWeight: 'bold' }}>
                          {Math.round(log.risk_score * 100)}%
                        </td>
                        <td>
                          <span className="mono" style={{ fontSize: '0.8rem', color: log.speaker_verified ? 'var(--neon-green)' : 'var(--neon-red)' }}>
                            {log.speaker_verified ? 'MATCH' : 'MISMATCH'}
                          </span>
                        </td>
                        <td className="mono" style={{ color: 'var(--text-secondary)' }}>
                          {log.latency_ms.toFixed(1)} ms
                        </td>
                      </tr>
                    ))
                  ) : (
                    <tr>
                      <td colSpan={7} style={{ textAlign: 'center', color: 'var(--text-secondary)', fontStyle: 'italic', padding: '2rem' }}>
                        No call logs present in forensic database yet.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      </main>
      <SpeedInsights />
    </div>
  );
}
