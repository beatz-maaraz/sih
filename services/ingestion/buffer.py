import numpy as np

class SlidingAudioBuffer:
    """
    Accumulates streaming PCM float32 audio samples at a target sample rate (e.g., 16000Hz)
    and extracts overlapping windows of a fixed size (e.g., 1.0 second window) with a 
    specified step size (e.g., 0.5 second step for 50% overlap).
    """
    def __init__(self, sample_rate: int = 16000, window_duration: float = 1.0, step_duration: float = 0.5):
        self.sample_rate = sample_rate
        self.window_size = int(sample_rate * window_duration)
        self.step_size = int(sample_rate * step_duration)
        
        # Internal buffer for samples
        self.buffer = np.zeros(0, dtype=np.float32)
        
    def extend(self, chunk: np.ndarray):
        """
        Append new PCM float32 samples to the buffer.
        """
        if chunk.dtype != np.float32:
            chunk = chunk.astype(np.float32)
        self.buffer = np.append(self.buffer, chunk)
        
    def has_next_window(self) -> bool:
        """
        Checks if there are enough samples to extract at least one full window.
        """
        return len(self.buffer) >= self.window_size
        
    def get_next_window(self) -> np.ndarray:
        """
        Retrieves the oldest window of size `window_size` and advances the buffer
        by `step_size`, maintaining overlap.
        Returns None if not enough samples are available.
        """
        if not self.has_next_window():
            return None
            
        # Extract window
        window = self.buffer[:self.window_size]
        
        # Advance the buffer by step size (leaves overlap)
        self.buffer = self.buffer[self.step_size:]
        
        return window

    def clear(self):
        """
        Resets the internal buffer state.
        """
        self.buffer = np.zeros(0, dtype=np.float32)
        
    def get_buffered_duration(self) -> float:
        """
        Returns the duration of the currently buffered audio in seconds.
        """
        return len(self.buffer) / self.sample_rate
