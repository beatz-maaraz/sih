import unittest
import numpy as np
from services.inference.classifier import VoiceEnsembleClassifier

class TestSpoofDetectionAccuracy(unittest.TestCase):
    def setUp(self):
        self.classifier = VoiceEnsembleClassifier()
        self.sr = 16000
        self.chunk_duration = 1.0  # 1 second
        self.num_samples = int(self.sr * self.chunk_duration)

    def generate_authentic_speech_simulation(self) -> np.ndarray:
        """
        Simulates authentic speech with rich harmonic structures, pitch variations,
        and continuous high-frequency sibilants (up to 8kHz).
        """
        t = np.linspace(0, self.chunk_duration, self.num_samples)
        
        # Fundamental pitch frequency (120Hz male average) with variation (vocal vibrato)
        f0 = 120 + 10 * np.sin(2 * np.pi * 5 * t)
        
        # Build harmonics (F0, F1, F2...)
        signal = np.zeros_like(t)
        for i in range(1, 10):
            # Harmonic decay
            amplitude = 1.0 / (i ** 1.5)
            signal += amplitude * np.sin(2 * np.pi * f0 * i * t)
            
        # Add random high-frequency sibilance/noise (e.g., representing "s", "f" sounds)
        # Sibilants have high energy spread dynamically
        noise = np.random.normal(0, 0.15, size=self.num_samples)
        # bandpass noise above 4kHz
        fft_noise = np.fft.rfft(noise)
        freqs = np.fft.rfftfreq(self.num_samples, d=1.0/self.sr)
        fft_noise[freqs < 4000] = 0.0
        filtered_noise = np.fft.irfft(fft_noise, n=self.num_samples)
        
        # Apply dynamic envelope to make sibilants highly variable over frames (vocal dynamics)
        envelope = 0.05 + 0.95 * np.square(np.sin(2 * np.pi * 4 * t))
        signal += filtered_noise * envelope
        
        # Normalize
        signal /= (np.max(np.abs(signal)) + 1e-10)
        return signal.astype(np.float32)

    def generate_synthetic_speech_simulation(self) -> np.ndarray:
        """
        Simulates cloned synthetic speech showing typical vocoder artifacts:
        - Sharp frequency cutoff at 7.5kHz (loss of high band energy).
        - Low high-frequency variance (highly regular sibilants).
        """
        t = np.linspace(0, self.chunk_duration, self.num_samples)
        f0 = 120 + 2 * np.sin(2 * np.pi * 1 * t)  # Flat, robotic pitch
        
        signal = np.zeros_like(t)
        for i in range(1, 10):
            amplitude = 1.0 / (i ** 1.5)
            signal += amplitude * np.sin(2 * np.pi * f0 * i * t)
            
        # Add highly uniform static high-frequency noise
        noise = np.random.normal(0, 0.02, size=self.num_samples) # much lower variance sibilants
        
        combined = signal + noise
        
        # Apply a sharp lowpass filter at 7.5kHz (capturing ElevenLabs/XTTS 8kHz limits)
        fft_signal = np.fft.rfft(combined)
        freqs = np.fft.rfftfreq(self.num_samples, d=1.0/self.sr)
        fft_signal[freqs >= 7500] = 0.0  # Cutoff
        
        filtered = np.fft.irfft(fft_signal, n=self.num_samples)
        
        # Normalize
        filtered /= (np.max(np.abs(filtered)) + 1e-10)
        return filtered.astype(np.float32)

    def test_eer_and_classification_metrics(self):
        """
        Evaluates the classifier against 50 authentic and 50 synthetic simulated samples,
        computes Equal Error Rate (EER) and validates that the EER is below 5%.
        """
        labels = []  # 0 for authentic, 1 for synthetic
        scores = []  # Classifier outputs
        
        # Generate and evaluate 50 authentic samples
        for _ in range(50):
            sample = self.generate_authentic_speech_simulation()
            score = self.classifier.predict_spoofing(sample, self.sr)
            scores.append(score)
            labels.append(0)
            
        # Generate and evaluate 50 synthetic samples
        for _ in range(50):
            sample = self.generate_synthetic_speech_simulation()
            score = self.classifier.predict_spoofing(sample, self.sr)
            scores.append(score)
            labels.append(1)
            
        scores = np.array(scores)
        labels = np.array(labels)
        
        # Calculate Equal Error Rate (EER)
        thresholds = np.linspace(0.0, 1.0, 200)
        fpr_list = []
        fnr_list = []
        
        for t in thresholds:
            preds = (scores >= t).astype(int)
            # FPR = FP / (FP + TN) -> FP is pred=1 when label=0
            fp = np.sum((preds == 1) & (labels == 0))
            tn = np.sum((preds == 0) & (labels == 0))
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            
            # FNR = FN / (FN + TP) -> FN is pred=0 when label=1
            fn = np.sum((preds == 0) & (labels == 1))
            tp = np.sum((preds == 1) & (labels == 1))
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
            
            fpr_list.append(fpr)
            fnr_list.append(fnr)
            
        fpr_list = np.array(fpr_list)
        fnr_list = np.array(fnr_list)
        
        # Find index where FPR and FNR are equal (or closest)
        idx = np.nanargmin(np.abs(fpr_list - fnr_list))
        eer = (fpr_list[idx] + fnr_list[idx]) / 2.0
        eer_threshold = thresholds[idx]
        
        print(f"\n[EVALUATION] Equal Error Rate (EER): {eer * 100:.2f}%")
        print(f"[EVALUATION] EER Decision Threshold: {eer_threshold:.4f}")
        print(f"[EVALUATION] Authentic mean risk score: {np.mean(scores[labels == 0]):.3f}")
        print(f"[EVALUATION] Synthetic mean risk score: {np.mean(scores[labels == 1]):.3f}")
        
        # Verify EER target (must be < 5.0% for SIH functional requirements)
        self.assertLess(eer, 0.05, f"Equal Error Rate (EER) of {eer * 100:.2f}% exceeded 5% limit!")

if __name__ == '__main__':
    unittest.main()
