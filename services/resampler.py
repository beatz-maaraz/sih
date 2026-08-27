import numpy as np

def bytes_to_float32_pcm(audio_bytes: bytes, sample_width: int = 2) -> np.ndarray:
    """
    Converts raw integer PCM bytes (default 16-bit / 2-bytes) to a float32 numpy array normalized between -1.0 and 1.0.
    """
    if sample_width == 2:
        # 16-bit signed integer
        data = np.frombuffer(audio_bytes, dtype=np.int16)
        return data.astype(np.float32) / 32768.0
    elif sample_width == 1:
        # 8-bit unsigned integer
        data = np.frombuffer(audio_bytes, dtype=np.uint8)
        return (data.astype(np.float32) - 128.0) / 128.0
    elif sample_width == 4:
        # 32-bit float
        return np.frombuffer(audio_bytes, dtype=np.float32).copy()
    else:
        raise ValueError(f"Unsupported sample width: {sample_width}")

def stereo_to_mono(audio: np.ndarray) -> np.ndarray:
    """
    Converts multi-channel audio (2D array) to mono (1D array) by averaging channels.
    """
    if len(audio.shape) > 1 and audio.shape[1] > 1:
        return np.mean(audio, axis=1)
    return audio

def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """
    Resamples audio array to target sample rate using fast numpy linear interpolation.
    """
    if orig_sr == target_sr or len(audio) == 0:
        return audio
        
    duration = len(audio) / orig_sr
    num_target_samples = int(duration * target_sr)
    
    # Generate old and new sample time steps
    old_indices = np.arange(len(audio))
    new_indices = np.linspace(0, len(audio) - 1, num_target_samples)
    
    # Interpolate
    resampled = np.interp(new_indices, old_indices, audio)
    return resampled.astype(np.float32)

def normalize_input_stream(audio_bytes: bytes, orig_sr: int, target_sr: int = 16000, sample_width: int = 2) -> np.ndarray:
    """
    Runs complete ingestion pipeline: raw bytes -> float32 -> mono -> resampled to 16kHz mono.
    """
    float_audio = bytes_to_float32_pcm(audio_bytes, sample_width)
    mono_audio = stereo_to_mono(float_audio)
    resampled = resample_audio(mono_audio, orig_sr, target_sr)
    return resampled
