import unittest
import numpy as np
from services.inference.features import extract_speaker_embedding
from services.inference.classifier import VoiceEnsembleClassifier

def mulaw_compress(x: np.ndarray, mu: int = 255) -> np.ndarray:
    """
    Compresses a float32 audio signal using mu-law encoding (G.711 standard).
    """
    sign = np.sign(x)
    abs_x = np.abs(x)
    # Log compression
    compressed = sign * (np.log(1.0 + mu * abs_x) / np.log(1.0 + float(mu)))
    # Quantize to 8-bit integer range (-128 to 127)
    quantized = np.round(compressed * 127.0)
    return quantized / 127.0  # Scale back to (-1.0, 1.0)

def mulaw_expand(y: np.ndarray, mu: int = 255) -> np.ndarray:
    """
    Reconstructs a mu-law encoded signal back to linear PCM space.
    """
    sign = np.sign(y)
    abs_y = np.abs(y)
    # Inverse log expansion
    expanded = sign * ((1.0 + float(mu))**abs_y - 1.0) / float(mu)
    return expanded

class TestCodecRobustness(unittest.TestCase):
    def setUp(self):
        self.classifier = VoiceEnsembleClassifier()
        self.sr = 16000
        self.duration = 1.5
        self.num_samples = int(self.sr * self.duration)

    def generate_natural_voice_simulation(self) -> np.ndarray:
        """
        Generates simulated natural speech with rich frequency profiles and dynamic sibilants.
        """
        t = np.linspace(0, self.duration, self.num_samples)
        f0 = 130 + 8 * np.sin(2 * np.pi * 3 * t)
        
        signal = np.zeros_like(t)
        for i in range(1, 8):
            signal += (1.0 / i) * np.sin(2 * np.pi * f0 * i * t)
            
        # Dynamic high-frequency sibilance
        noise = np.random.normal(0, 0.15, size=self.num_samples)
        fft_noise = np.fft.rfft(noise)
        freqs = np.fft.rfftfreq(self.num_samples, d=1.0/self.sr)
        fft_noise[freqs < 4000] = 0.0
        filtered_noise = np.fft.irfft(fft_noise, n=self.num_samples)
        
        envelope = 0.05 + 0.95 * np.square(np.sin(2 * np.pi * 4 * t))
        signal += filtered_noise * envelope
        
        # Normalize
        signal /= np.max(np.abs(signal))
        return signal.astype(np.float32)

    def test_g711_codec_robustness(self):
        """
        Compares biometrics embeddings and synthetic classifiers under G.711 mu-law codec loss.
        """
        original_audio = self.generate_natural_voice_simulation()
        
        # 1. Apply mu-law compression and expansion (simulating telephonic line)
        compressed_audio = mulaw_compress(original_audio, mu=255)
        reconstructed_audio = mulaw_expand(compressed_audio, mu=255)
        
        # 2. Extract speaker embeddings
        original_emb = extract_speaker_embedding(original_audio, self.sr)
        reconstructed_emb = extract_speaker_embedding(reconstructed_audio, self.sr)
        
        # 3. Calculate Cosine Similarity between original and codec-degraded embedding
        dot_product = np.dot(original_emb, reconstructed_emb)
        norm_orig = np.linalg.norm(original_emb)
        norm_recon = np.linalg.norm(reconstructed_emb)
        similarity = dot_product / (norm_orig * norm_recon + 1e-10)
        
        print(f"\n[CODEC TEST] G.711 Reconstructed Biometric Similarity: {similarity * 100:.2f}%")
        
        # Verify biometric matching robustness (similarity should remain high, > 0.85)
        self.assertGreater(similarity, 0.85, "Biometric embedding degraded significantly under G.711 compression!")
        
        # 4. Verify synthetic classification does not false-trigger on codec noise
        orig_risk = self.classifier.predict_spoofing(original_audio, self.sr)
        recon_risk = self.classifier.predict_spoofing(reconstructed_audio, self.sr)
        
        print(f"[CODEC TEST] Original Voice Risk Score: {orig_risk:.3f}")
        print(f"[CODEC TEST] Codec Reconstructed Voice Risk Score: {recon_risk:.3f}")
        
        self.assertLess(recon_risk, 0.40, "Codec compression noise triggered a false synthetic voice positive warning!")

if __name__ == '__main__':
    unittest.main()
