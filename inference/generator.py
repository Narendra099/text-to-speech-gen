import os
import re
import torch
from TTS.api import TTS
import librosa
import soundfile as sf
import noisereduce as nr
from pydub import AudioSegment

class TTSGenerator:
    def __init__(self, model_name="tts_models/multilingual/multi-dataset/xtts_v2", use_gpu=True):
        """
        Initializes the TTS Generator. Uses XTTSv2 by default for zero-shot cloning.
        """
        self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        print(f"Loading TTS Model: {model_name} on {self.device}...")
        try:
            self.tts = TTS(model_name).to(self.device)
            self.model_loaded = True
        except Exception as e:
            print(f"Error loading model: {e}")
            self.tts = None
            self.model_loaded = False

        # Tech Word Dictionary for Pronunciation
        self.tech_dictionary = {
            r'\bAI\b': 'A. I.',
            r'\bGPU\b': 'G. P. U.',
            r'\bGPUs\b': 'G. P. U.s',
            r'\bAPI\b': 'A. P. I.',
            r'\bAPIs\b': 'A. P. I.s',
            r'\bAWS\b': 'A. W. S.',
            r'\bUI\b': 'U. I.',
            r'\bUX\b': 'U. X.',
            r'\bTTS\b': 'T. T. S.',
            r'\bCoqui\b': 'Cokey' # Approximation for brand name
        }

    def _preprocess_text(self, text):
        """Applies pronunciation rules for tech words."""
        for pattern, replacement in self.tech_dictionary.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        # Handle simple SSML emphasis (e.g., <strong>text</strong> or *text*)
        # We can simulate emphasis by adding slight pauses or exclamation marks
        text = re.sub(r'<strong>(.*?)</strong>', r'\1!', text)
        text = re.sub(r'\*(.*?)\*', r'\1!', text)
        return text

    def _split_into_sentences(self, text):
        """Splits a large paragraph into naturally chunked sentences for stable long-form XTTS synthesis."""
        # Split by ., !, ?, or newlines, keeping the delimiter
        sentences = re.split(r'(?<=[.!?\n])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _parse_ssml_breaks(self, text):
        """
        Parses <break time="Xs"/> tags and automatically chunks long text into sentences.
        Returns a list of tuples: (type, content)
        """
        parts = []
        pattern = re.compile(r'(<break\s+time="([0-9.]+)s"\s*/>)')
        
        last_idx = 0
        for match in pattern.finditer(text):
            duration = float(match.group(2))
            text_chunk = text[last_idx:match.start()].strip()
            
            if text_chunk:
                for sentence in self._split_into_sentences(text_chunk):
                    parts.append(('text', sentence))
                
            parts.append(('break', duration))
            last_idx = match.end()
            
        remaining = text[last_idx:].strip()
        if remaining:
            for sentence in self._split_into_sentences(remaining):
                parts.append(('text', sentence))
            
        if not parts:
            for sentence in self._split_into_sentences(text.strip()):
                parts.append(('text', sentence))
            
        return parts

    def _apply_emotion_profile(self, emotion, speed, pitch):
        """Adjusts baseline speed and pitch based on emotion selection."""
        if emotion == "excited":
            return speed * 1.15, pitch + 2.0
        elif emotion == "serious":
            return speed * 0.90, pitch - 1.5
        return speed, pitch

    def _apply_artifact_reduction(self, audio_segment):
        """Applies mild denoising to reduce vocoder robotic artifacts and hiss."""
        # pydub to numpy for noisereduce
        samples = audio_segment.get_array_of_samples()
        sr = audio_segment.frame_rate
        
        # Apply mild noisereduce
        reduced = nr.reduce_noise(y=samples, sr=sr, prop_decrease=0.25)
        
        # Reconstruct AudioSegment
        cleaned_audio = audio_segment._spawn(reduced.tobytes())
        return cleaned_audio

    def generate_speech(self, text, output_path, speaker_wav=None, language="en", speed=1.0, pitch=0.0, emotion="neutral"):
        """
        Generates speech using the provided text, processing SSML, tech words, and emotions.
        """
        if not self.model_loaded:
            return False, "Model is not loaded."

        try:
            # 1. Preprocess Text & Apply Emotion Modifier
            processed_text = self._preprocess_text(text)
            mod_speed, mod_pitch = self._apply_emotion_profile(emotion, speed, pitch)
            
            # 2. Parse SSML Breaks
            chunks = self._parse_ssml_breaks(processed_text)
            
            final_audio = AudioSegment.empty()
            temp_chunk_path = "inference/temp_chunk.wav"
            
            # Ensure inference directory exists
            os.makedirs("inference", exist_ok=True)
            
            for chunk_type, content in chunks:
                if chunk_type == 'break':
                    # Add exactly 'content' seconds of silence
                    silence = AudioSegment.silent(duration=int(content * 1000))
                    final_audio += silence
                elif chunk_type == 'text':
                    # Generate TTS for this chunk
                    if self.tts.is_multi_speaker:
                        if not speaker_wav:
                            # XTTSv2 requires a voice sample to extract speaker latents
                            return False, "You must upload a Speaker Reference (.wav) file for this model to clone."
                        
                        self.tts.tts_to_file(
                            text=content, 
                            speaker_wav=speaker_wav, 
                            language=language if self.tts.is_multi_lingual else None, 
                            file_path=temp_chunk_path
                        )
                    else:
                        self.tts.tts_to_file(text=content, file_path=temp_chunk_path)
                        
                    # Apply Pitch & Speed Modifiers
                    self._apply_post_processing(temp_chunk_path, mod_speed, mod_pitch)
                    
                    # Read chunk into AudioSegment and append
                    chunk_audio = AudioSegment.from_file(temp_chunk_path)
                    final_audio += chunk_audio
            
            # 3. Artifact Reduction (De-hiss vocoder output)
            final_audio = self._apply_artifact_reduction(final_audio)
            
            # Save final composition
            final_audio.export(output_path, format="wav")
            
            if os.path.exists(temp_chunk_path):
                os.remove(temp_chunk_path)
                
            return True, f"Audio generated successfully at {output_path}"
        except Exception as e:
            return False, f"Error generating speech: {str(e)}"

    def _apply_post_processing(self, file_path, speed, pitch):
        """
        Applies speed and pitch modifications using librosa/soundfile.
        """
        # Note: If no modifications are made, skip loading/saving to preserve exact quality
        if speed == 1.0 and pitch == 0.0:
            return

        y, sr = librosa.load(file_path, sr=None)
        
        if pitch != 0.0:
            y = librosa.effects.pitch_shift(y=y, sr=sr, n_steps=pitch)
            
        if speed != 1.0:
            y = librosa.effects.time_stretch(y=y, rate=speed)
            
        sf.write(file_path, y, sr)

    def generate_batch(self, texts, output_dir, speaker_wav=None, language="en", emotion="neutral"):
        """
        Batch process multiple texts. 
        texts: List of tuples -> (filename, text)
        """
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        results = []
        for filename, text in texts:
            out_path = os.path.join(output_dir, f"{filename}.wav")
            success, msg = self.generate_speech(text, out_path, speaker_wav, language, emotion=emotion)
            results.append((filename, success, msg))
            
        return results
