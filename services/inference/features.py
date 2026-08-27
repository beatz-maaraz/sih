import numpy as np
import scipy.fftpack
from scipy.signal import get_window

def create_linear_filterbank(sr: int, n_fft: int, n_filters: int = 40, fmin: float = 0.0, fmax: float = None) -> np.ndarray:
    """
    Creates a linear frequency triangular filterbank matrix.
    """
    if fmax is None:
        fmax = sr / 2.0
        
    # Linearly spaced frequencies between fmin and fmax
    freq_points = np.linspace(fmin, fmax, n_filters + 2)
    # Map frequencies to FFT bin indices
    bin_points = np.floor((n_fft + 1) * freq_points / sr).astype(int)
    
    # Clip indices to prevent overflow
    bin_points = np.clip(bin_points, 0, n_fft // 2)
    
    filters = np.zeros((n_filters, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_filters):
        start = bin_points[i]
        peak = bin_points[i+1]
        end = bin_points[i+2]
        
        # Left slope
        if peak > start:
            filters[i, start:peak] = np.arange(start, peak) - start
            filters[i, start:peak] /= (peak - start)
            
        # Right slope
        if end > peak:
            filters[i, peak:end] = end - np.arange(peak, end)
            filters[i, peak:end] /= (end - peak)
            
    return filters

def compute_lfcc(audio: np.ndarray, sr: int = 16000, n_fft: int = 512, hop_length: int = 160, 
                 n_lfcc: int = 13, n_filters: int = 40) -> np.ndarray:
    """
    Computes Linear Frequency Cepstral Coefficients (LFCC) for an audio signal.
    """
    # Create window
    win = get_window('hamming', n_fft, fftbins=True)
    
    # Frame segmenting
    num_frames = (len(audio) - n_fft) // hop_length + 1
    if num_frames <= 0:
        return np.zeros((n_lfcc, 1), dtype=np.float32)
        
    # Get linear filterbank
    filters = create_linear_filterbank(sr, n_fft, n_filters)
    
    lfcc_frames = []
    for i in range(num_frames):
        start = i * hop_length
        frame = audio[start:start + n_fft] * win
        
        # Power Spectrum
        fft_mag = np.abs(np.fft.rfft(frame, n_fft))
        power_spec = np.square(fft_mag)
        
        # Apply filterbank
        fb_energies = np.dot(filters, power_spec)
        
        # Log energy (with safety floor)
        log_energies = np.log10(fb_energies + 1e-10)
        
        # Discrete Cosine Transform (Type-II)
        dct_coefs = scipy.fftpack.dct(log_energies, type=2, norm='ortho')
        lfcc_frames.append(dct_coefs[:n_lfcc])
        
    return np.array(lfcc_frames, dtype=np.float32).T  # Returns shape (n_lfcc, num_frames)

def compute_spectral_cues(audio: np.ndarray, sr: int = 16000, n_fft: int = 512, hop_length: int = 160):
    """
    Computes key spectral metrics (centroid, rolloff, flatness) across frames.
    """
    win = get_window('hamming', n_fft, fftbins=True)
    num_frames = (len(audio) - n_fft) // hop_length + 1
    if num_frames <= 0:
        return 0.0, 0.0, 0.0, 0.0
        
    centroids = []
    rolloffs = []
    flatnesses = []
    high_freq_energies = []
    
    freqs = np.fft.rfftfreq(n_fft, d=1.0/sr)
    
    for i in range(num_frames):
        start = i * hop_length
        frame = audio[start:start + n_fft] * win
        fft_mag = np.abs(np.fft.rfft(frame, n_fft))
        power = np.square(fft_mag)
        total_power = np.sum(power) + 1e-10
        
        # 1. Spectral Centroid
        centroid = np.sum(freqs * power) / total_power
        centroids.append(centroid)
        
        # 2. Spectral Rolloff (98% energy threshold)
        cum_power = np.cumsum(power)
        rolloff_idx = np.where(cum_power >= 0.98 * cum_power[-1])[0]
        rolloff = freqs[rolloff_idx[0]] if len(rolloff_idx) > 0 else freqs[-1]
        rolloffs.append(rolloff)
        
        # 3. Spectral Flatness (Geometric Mean / Arithmetic Mean)
        geo_mean = np.exp(np.mean(np.log(power + 1e-12)))
        arith_mean = np.mean(power) + 1e-12
        flatness = geo_mean / arith_mean
        flatnesses.append(flatness)
        
        # 4. High frequency energy ratio (above 6.5kHz)
        hf_idx = np.where(freqs >= 6500)[0]
        hf_energy = np.sum(power[hf_idx]) / total_power
        high_freq_energies.append(hf_energy)
        
    return float(np.mean(centroids)), float(np.mean(rolloffs)), float(np.mean(flatnesses)), float(np.mean(high_freq_energies))

def compute_mel_spectrogram(audio: np.ndarray, sr: int = 16000, n_fft: int = 512, hop_length: int = 160, n_mels: int = 64) -> np.ndarray:
    """
    Computes a basic log Mel-Spectrogram for visualization and XAI heatmaps.
    """
    # Simple Mel filterbank
    # Map Mel frequencies
    mels = np.linspace(0, 2595 * np.log10(1 + (sr / 2) / 700.0), n_mels + 2)
    hz = 700.0 * (10**(mels / 2595.0) - 1.0)
    bin_points = np.floor((n_fft + 1) * hz / sr).astype(int)
    bin_points = np.clip(bin_points, 0, n_fft // 2)
    
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        start, peak, end = bin_points[i], bin_points[i+1], bin_points[i+2]
        if peak > start:
            fb[i, start:peak] = (np.arange(start, peak) - start) / (peak - start)
        if end > peak:
            fb[i, peak:end] = (end - np.arange(peak, end)) / (end - peak)
            
    win = get_window('hamming', n_fft, fftbins=True)
    num_frames = (len(audio) - n_fft) // hop_length + 1
    if num_frames <= 0:
        return np.zeros((n_mels, 1), dtype=np.float32)
        
    mel_frames = []
    for i in range(num_frames):
        start = i * hop_length
        frame = audio[start:start + n_fft] * win
        fft_mag = np.abs(np.fft.rfft(frame, n_fft))
        power = np.square(fft_mag)
        mel_energy = np.dot(fb, power)
        log_mel = np.log10(mel_energy + 1e-5)
        mel_frames.append(log_mel)
        
    return np.array(mel_frames, dtype=np.float32).T

def extract_speaker_embedding(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """
    Extracts a speaker identity biometric embedding.
    Uses mean and variance of MFCC coefficients over the chunk as a d-vector approximation.
    """
    # Simple MFCC computation
    # Mel-scale filterbank (40 filters)
    n_mels = 20
    mel_spec = compute_mel_spectrogram(audio, sr, n_fft=512, hop_length=160, n_mels=n_mels)
    
    # DCT to get MFCCs
    mfcc = scipy.fftpack.dct(mel_spec, type=2, norm='ortho', axis=0)[:13]
    
    # Average across frames to get identity vector (13-dim)
    mean_vec = np.mean(mfcc, axis=1)
    std_vec = np.std(mfcc, axis=1)
    
    # Combine to 26-dim vector, normalize
    embedding = np.concatenate([mean_vec, std_vec])
    norm = np.linalg.norm(embedding) + 1e-10
    return embedding / norm
