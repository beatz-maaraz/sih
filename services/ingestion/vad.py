import numpy as np

class EnergyVAD:
    """
    Lightweight, energy-based Voice Activity Detector (VAD) with hangover time.
    Calculates short-time energy of audio frames and applies thresholding to 
    decide if active speech is present, filtering out quiet pauses or static noise.
    """
    def __init__(self, sample_rate: int = 16000, frame_duration_ms: int = 30, 
                 energy_threshold: float = 0.005, hangover_frames: int = 8):
        self.sample_rate = sample_rate
        self.frame_size = int(sample_rate * (frame_duration_ms / 1000.0))
        self.energy_threshold = energy_threshold
        self.hangover_frames = hangover_frames
        
        self.hangover_counter = 0
        self.is_speech_active = False

    def is_speech(self, audio_chunk: np.ndarray) -> bool:
        """
        Processes an audio chunk and returns True if speech is detected,
        incorporating hangover frames to prevent clipping word endings.
        """
        if len(audio_chunk) == 0:
            return False
            
        # Segment chunk into frames
        num_frames = max(1, len(audio_chunk) // self.frame_size)
        frames = np.array_split(audio_chunk, num_frames)
        
        speech_in_chunk = False
        for frame in frames:
            if len(frame) == 0:
                continue
            # Compute Root Mean Square (RMS) energy
            rms = np.sqrt(np.mean(np.square(frame)))
            
            if rms > self.energy_threshold:
                self.hangover_counter = self.hangover_frames
                speech_in_chunk = True
            else:
                if self.hangover_counter > 0:
                    self.hangover_counter -= 1
                    speech_in_chunk = True
                    
        self.is_speech_active = speech_in_chunk
        return self.is_speech_active
