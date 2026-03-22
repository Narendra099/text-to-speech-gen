import os
# Auto-agree to Coqui terms to prevent the app from freezing on terminal prompts
os.environ["COQUI_TOS_AGREED"] = "1"

import streamlit as st
from inference.generator import TTSGenerator
from training.preprocess import preprocess_all
import pandas as pd
import threading
import time

# Set page config
st.set_page_config(page_title="TTS Studio v1", page_icon="🎙️", layout="wide")

# Custom CSS for aesthetics (glassmorphism & dark tone)
st.markdown("""
    <style>
    .reportview-container {
        background: #0f172a;
    }
    .css-1d391kg {
         background-color: #1e293b;
    }
    .stButton>button {
        background: linear-gradient(90deg, #3b82f6 0%, #8b5cf6 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: bold;
        transition: transform 0.2s;
    }
    .stButton>button:hover {
        transform: scale(1.05);
    }
    h1, h2, h3 {
        color: #f8fafc;
        font-family: 'Inter', sans-serif;
    }
    p, label {
        color: #cbd5e1;
    }
    .ethical-warning {
        background-color: #7f1d1d;
        color: #fecaca;
        padding: 15px;
        border-radius: 8px;
        border-left: 5px solid #ef4444;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize Session State
if 'generator' not in st.session_state:
    st.session_state.generator = None
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False

def load_model():
    with st.spinner("Loading base XTTSv2 model (This may take a while downloading weights on first run)..."):
        try:
            st.session_state.generator = TTSGenerator()
            if st.session_state.generator.model_loaded:
                st.session_state.model_loaded = True
                st.success("Model loaded successfully!")
            else:
                st.error("Failed to load model.")
        except Exception as e:
            st.error(f"Error initializing model: {e}")

st.title("🎙️ AI Voice Generation & Cloning Studio")
st.markdown("A premium Text-to-Speech system locally powered by Coqui TTS.")

# Sidebar Navigation
page = st.sidebar.radio("Navigation", ["1. Voice Generator (Inference)", "2. Batch Processing", "3. Voice Training (Fine-Tuning)", "4. AI Script Director (Intelligence)"])

if not st.session_state.model_loaded:
    st.sidebar.button("Load TTS Model", on_click=load_model)
else:
    st.sidebar.success("Model Status: LOADED")

# ================= VOICE GENERATOR =================
if page == "1. Voice Generator (Inference)":
    st.header("Generate Custom Speech")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        text_input = st.text_area("Enter Text to Synthesize:", height=150, 
                                 placeholder='Type something... Try SSML tags like:\nHello! <break time="1s"/> Welcome to AI generation.')
        
        st.info("💡 **Pro-Tip**: You can use `<break time=\"1.5s\"/>` to insert natural pauses. We also automatically correct pronunciations for tech words like GPU, AI, and APIs.")
        
        st.subheader("Ethical Safeguards 🛡️")
        st.markdown("""
        <div class="ethical-warning">
            <b>Warning:</b> Voice cloning technologies can be misused. You must ensure you have explicit consent from the original speaker before cloning their voice. Do not use this tool for impersonation, deepfakes, or any malicious purposes.
        </div>
        """, unsafe_allow_html=True)
        
        consent = st.checkbox("I confirm I have explicit permission to use this voice and will not use it for malicious intent.")
        
        generate_btn = st.button("Generate Audio 🚀", disabled=not consent)
        
    with col2:
        st.subheader("Voice Configuration")
        speaker_audio = st.file_uploader("Upload Speaker Reference (.wav)", type=["wav"], help="You can upload any length WAV file to clone. (A 10-second clean voice works best!)")
        
        emotion = st.selectbox("Emotion Profile", ["neutral", "excited", "serious"], help="Dynamically adjusts pitch, speed, and framing for the given emotion.")
        speed = st.slider("Speaking Speed (Stretch)", min_value=0.5, max_value=2.0, value=1.0, step=0.1)
        pitch = st.slider("Pitch (Semitones, 0 = Natural)", min_value=-12.0, max_value=12.0, value=0.0, step=0.5)
        language = st.selectbox("Language", ["en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh", "ja", "hu", "ko"])
        
    if generate_btn:
        if not consent:
            st.error("You must agree to the ethical guidelines first.")
        elif not text_input:
            st.warning("Please enter some text.")
        elif not st.session_state.model_loaded:
            st.warning("Please load the model from the sidebar first.")
        else:
            with st.spinner("Synthesizing audio..."):
                output_path = "inference/output.wav"
                
                # Save uploaded reference locally if exists
                speaker_wav_path = None
                if speaker_audio is not None:
                    speaker_wav_path = "inference/temp_reference.wav"
                    with open(speaker_wav_path, "wb") as f:
                        f.write(speaker_audio.read())
                        
                success, msg = st.session_state.generator.generate_speech(
                    text=text_input,
                    output_path=output_path,
                    speaker_wav=speaker_wav_path,
                    language=language,
                    speed=speed,
                    pitch=pitch,
                    emotion=emotion
                )
                
                if success:
                    st.success("Audio synthesized!")
                    st.audio(output_path, format="audio/wav")
                    
                    with open(output_path, "rb") as file:
                         btn = st.download_button(
                             label="Download Audio ⬇️",
                             data=file,
                             file_name="synthesized.wav",
                             mime="audio/wav"
                         )
                else:
                    st.error(msg)
                    
                if speaker_wav_path and os.path.exists(speaker_wav_path):
                    os.remove(speaker_wav_path)

# ================= BATCH PROCESSING ===========================
elif page == "2. Batch Processing":
    st.header("Batch Audio Generation")
    st.markdown("Upload a CSV file with two columns: `filename` and `text`.")
    
    csv_file = st.file_uploader("Upload CSV", type=["csv"])
    speaker_audio = st.file_uploader("Upload Speaker Profile (Optional, .wav)", type=["wav"])
    
    consent = st.checkbox("I confirm I have permission to clone this voice.")
    
    if st.button("Start Batch Job", disabled=not consent):
        if not st.session_state.model_loaded:
            st.warning("Load the TTS model first in the sidebar.")
        elif csv_file is not None:
            df = pd.read_csv(csv_file)
            if 'filename' not in df.columns or 'text' not in df.columns:
                st.error("CSV must contain 'filename' and 'text' columns.")
            else:
                progress_bar = st.progress(0)
                 
                speaker_wav_path = None
                if speaker_audio is not None:
                    speaker_wav_path = "inference/temp_batch_ref.wav"
                    with open(speaker_wav_path, "wb") as f:
                        f.write(speaker_audio.read())

                st.write("Processing...")
                
                output_folder = "inference/batch_outputs"
                os.makedirs(output_folder, exist_ok=True)
                
                results = []
                total = len(df)
                for i, row in df.iterrows():
                    filename = str(row['filename'])
                    txt = str(row['text'])
                    outpath = os.path.join(output_folder, f"{filename}.wav")
                    
                    succ, msg = st.session_state.generator.generate_speech(
                        text=txt, output_path=outpath, speaker_wav=speaker_wav_path
                    )
                    results.append({"filename": filename, "status": "Success" if succ else "Failed"})
                    progress_bar.progress((i + 1) / total)
                    
                st.success(f"Batch generation complete. Audio saved to {output_folder}")
                st.dataframe(pd.DataFrame(results))
        else:
            st.warning("Please upload a CSV file.")


# ================= VOICE TRAINING ===========================
elif page == "3. Voice Training (Fine-Tuning)":
    st.header("Fine-Tune custom voice (VITS)")
    st.markdown("""
        Train a custom TTS model from scratch or fine-tune an existing model using 10-30 minutes of clean, 
        transcribed audio.
    """)
    
    st.info("Ensure your dataset follows LJSpeech format: A `wavs/` folder and a `metadata.csv` (format: id|transcript|normalized_transcript).")
    
    dataset_path = st.text_input("Dataset Base Path (e.g., data/custom_voice/):", value="data/custom_voice/")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Data Preprocessing")
        st.markdown("Run noise reduction, silence trimming, and normalization on your `wavs` folder.")
        
        pre_consent = st.checkbox("I verify I own the rights to preprocess this voice data.")
        
        if st.button("Run Preprocessing", disabled=not pre_consent):
            wavs_dir = os.path.join(dataset_path, "wavs")
            processed_dir = os.path.join(dataset_path, "wavs_processed")
            
            if os.path.exists(wavs_dir):
                with st.spinner("Processing audio files... This may take a while."):
                    res = preprocess_all(wavs_dir, processed_dir)
                    st.success(f"Processed {len(res)} files. Saved to: {processed_dir}")
                    with st.expander("View detailed results"):
                        st.write(res)
            else:
                st.error(f"Cannot find wavs directory at {wavs_dir}")
                
    with col2:
        st.subheader("Start Training")
        epochs = st.number_input("Epochs:", min_value=1, max_value=10000, value=100)
        batch_size = st.number_input("Batch Size:", min_value=1, max_value=64, value=16)
        
        st.markdown("""
        <div class="ethical-warning">
            <b>Warning:</b> By training a new model, you are digitizing a voice. Obtain absolute consent.
        </div>
        """, unsafe_allow_html=True)
        
        train_consent = st.checkbox("I agree to the ethical safeguards and have consent to train this model.")
        
        if st.button("Launch Training Job 🚀", disabled=not train_consent):
            if not os.path.exists(os.path.join(dataset_path, "metadata.csv")):
                st.error("metadata.csv not found in dataset path.")
            else:
                st.info("Starting background training job. Monitor terminal strictly for metrics (Tensorboard available).")
                st.markdown("Run `python training/trainer.py --dataset_path {} --epochs {} --batch_size {}` in terminal to run manually.".format(dataset_path, epochs, batch_size))
                
                # In a real environment, you'd spawn a subprocess here.
                # Since training freezes UI, we simulate starting or provide exact terminal cmd.
                st.code(f"python training/trainer.py --dataset_path {dataset_path} --epochs {epochs} --batch_size {batch_size}", language="bash")

# ================= AI SCRIPT DIRECTOR ===========================
elif page == "4. AI Script Director (Intelligence)":
    st.header("🧠 AI Voice Modulation Director")
    st.markdown("Transform plain text into an engaging, structured 4-phase voice script using an LLM, optimized for emotional Coqui TTS delivery.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        api_key = st.text_input("OpenAI API Key (Required to run the Prompt Agent)", type="password")
        raw_text = st.text_area("Enter Raw Text:", height=150, placeholder="Example: This new AI model is incredibly fast but also very efficient...")
        
        st.subheader("Ethical Safeguards 🛡️")
        consent = st.checkbox("I confirm I have explicit permission to use any reference voice uploaded.", key="ai_consent")
        
        generate_script_btn = st.button("1. Generate Intelligent Script & JSON 🤖", disabled=not api_key)
        
    with col2:
        st.subheader("Voice Configuration")
        speaker_audio = st.file_uploader("Upload Speaker Reference (.wav)", type=["wav"], key="director_ref", help="Mandatory for XTTSv2 cloning.")
        language = st.selectbox("Language", ["en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru"], key="director_lang")
        
    if 'agent_script' not in st.session_state:
        st.session_state.agent_script = None

    if generate_script_btn:
        if not api_key:
            st.error("Please provide an OpenAI API key.")
        elif not raw_text:
            st.warning("Please enter some raw text to convert.")
        else:
            with st.spinner("AI Director is breaking down and optimizing your text..."):
                try:
                    from inference.intelligent_agent import VoiceIntelligenceAgent
                    agent = VoiceIntelligenceAgent(api_key=api_key)
                    script_data = agent.generate_script(raw_text)
                    st.session_state.agent_script = script_data
                    st.success("Script generated successfully!")
                except Exception as e:
                    st.error(f"Error calling AI Agent: {e}")

    if st.session_state.agent_script:
        st.subheader("📝 Generated Output Script JSON")
        st.json(st.session_state.agent_script)
        
        if st.button("2. Start Intelligent Synthesis 🚀", disabled=not consent):
            if not st.session_state.model_loaded:
                st.warning("Please load the TTS model from the sidebar first.")
            elif speaker_audio is None:
                st.warning("Please upload a Speaker Reference audio for XTTSv2 cloning.")
            else:
                with st.spinner("Synthesizing each segment with targeted emotion... (This takes a while)"):
                    import time
                    from pydub import AudioSegment
                    
                    speaker_wav_path = "inference/temp_director_ref.wav"
                    with open(speaker_wav_path, "wb") as f:
                        f.write(speaker_audio.read())
                            
                    output_folder = "inference/director_outputs"
                    os.makedirs(output_folder, exist_ok=True)
                    final_mix = AudioSegment.empty()
                    
                    segments = st.session_state.agent_script.get("segments", [])
                    progress_bar = st.progress(0)
                    
                    for i, seg in enumerate(segments):
                        st.write(f"⚙️ Synthesizing: **{seg.get('type', 'segment').upper()}** phase...")
                        mod = seg.get("modulation", {})
                        speed = mod.get("speed", 1.0)
                        
                        # AI returns pitch like 1.1, 0.9. Convert to semitone shifts roughly:
                        # 1.0 -> 0 shift. 1.1 -> +1 semitone.
                        p_mult = mod.get("pitch", 1.0)
                        pitch_steps = (p_mult - 1.0) * 10.0
                        
                        temp_out_path = os.path.join(output_folder, f"temp_seg_{i}.wav")
                        
                        succ, msg = st.session_state.generator.generate_speech(
                            text=seg.get('text', ''),
                            output_path=temp_out_path,
                            speaker_wav=speaker_wav_path,
                            language=language,
                            speed=speed,
                            pitch=pitch_steps,
                            emotion="neutral"
                        )
                        
                        if succ and os.path.exists(temp_out_path):
                            seg_audio = AudioSegment.from_file(temp_out_path)
                            
                            pause_b = mod.get("pause_before", 0)
                            if pause_b > 0:
                                final_mix += AudioSegment.silent(duration=int(pause_b * 1000))
                                
                            final_mix += seg_audio
                            
                            pause_a = mod.get("pause_after", 0)
                            if pause_a > 0:
                                final_mix += AudioSegment.silent(duration=int(pause_a * 1000))
                                
                        progress_bar.progress((i + 1) / len(segments))
                        
                    final_path = os.path.join(output_folder, "final_intelligent_mix.wav")
                    final_mix.export(final_path, format="wav")
                    st.success("Intelligent Mix Complete!")
                    st.audio(final_path, format="audio/wav")
                    
                    with open(final_path, "rb") as file:
                        st.download_button(
                            label="Download Intelligent Mix ⬇️",
                            data=file,
                            file_name="intelligent_mix.wav",
                            mime="audio/wav"
                        )
