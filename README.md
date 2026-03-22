# AI Voice Generation & Cloning Studio

A complete, locally-hosted Text-to-Speech (TTS) system built powered by **Coqui TTS**. Features zero-shot voice cloning (XTTSv2) and fine-tuning (VITS) capabilities wrapped in a beautiful, dark-themed Streamlit UI.

## Features
- **Zero-Shot Voice Cloning**: Clone any voice perfectly with just a 3-10 second sample.
- **Custom Model Fine-Tuning**: Train a VITS model from scratch or fine-tune it on 10-30 minutes of clean voice data.
- **Voice Modulation Intelligence (AI Director)**: Automatically restructure raw text into an engaging 4-phase script (Hook, Explain, Highlight, End) using an LLM to dynamically drive TTS emotion, pitch, speed, and pacing.
- **Data Preprocessing**: Built-in scripts for noise reduction, silence trimming, and audio normalization.
- **Batch Processing**: Generate multiple audio files from a CSV instantly.
- **Ethical Safeguards**: Explicit user consent checks before any synthesis or training to prevent malicious use.

---

## 🛠 Setup Guide

### 1. Prerequisites
- **OS**: Windows, Linux, or MacOS (Tested on MacOS & Linux).
- **Python**: Python 3.9 - 3.11.
- **Hardware**: For zero-shot cloning, an Nvidia GPU (CUDA) is highly recommended. For training (VITS), an Nvidia GPU with at least 8GB-12GB VRAM is required.
- **System Dependencies**:
  - `ffmpeg` (Required by `pydub` and `librosa` for reading audio formats).
    - Ubuntu: `sudo apt install ffmpeg`
    - Mac: `brew install ffmpeg`

### 2. Installation
1. Clone or navigate to this directory.
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: For GPU support on Windows/Linux, you may need to install the PyTorch CUDA version manually before installing `requirements.txt`. E.g.: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118`)*
   
4. **Optional (For AI Script Director)**: If you plan to use the AI Script Director feature, ensure you have the `openai` package installed (`pip install openai`) and have an API key ready.

### 3. Running the App
Start the Streamlit Web UI:
```bash
streamlit run app.py
```
Open your browser to the URL provided in the terminal (usually `http://localhost:8501`).

---

## 🎙 Inference Steps (Generation & Cloning)

1. Open the **"1. Voice Generator"** tab in the UI.
2. **Load Model**: In the sidebar, click `Load TTS Model` (This downloads the XTTSv2 weights on the first run, ~2GB).
3. **Upload Voice (Optional)**: Upload a 3-10s clean `.wav` of the target speaker.
4. **Configure Parameters**: Set language, pitch, and speed stretch. 
5. **Consent**: Check the ethical confirmation box.
6. **Generate**: Enter your text and click Generate. You can then listen and download the `output.wav`.

### Batch Processing
1. Navigate to the **"2. Batch Processing"** tab.
2. Upload a CSV file matching this format:
   ```csv
   filename,text
   intro_01,"Hello and welcome to the tutorial."
   outro_01,"Thank you for watching, please subscribe."
   ```
3. Upload an optional reference voice, accept the consent, and click Start. Outputs will be saved in `inference/batch_outputs/`.

### AI Script Director (Intelligent Generation)
1. Navigate to the **"4. AI Script Director"** tab.
2. **Enter API Key**: Provide an OpenAI API key to power the intelligence agent.
3. **Upload Voice**: Upload a reference speaker file if you are using the XTTSv2 cloning model.
4. **Enter Raw Text**: Type or paste any plain text.
5. **Generate Script**: Click the first button to let the AI rewrite the text into 4 optimized phases (Hook, Explain, Highlight, End), complete with modulation rules.
6. **Synthesize**: Review the JSON output and click the synthesis button. The app will automatically generate and stitch the audio clips using precise pitch/speed attributes. Outputs are saved in `inference/director_outputs/`.

---

## 🚀 Training Steps (Fine-Tuning VITS)

If you have 10-30 minutes of clean speech from a single speaker and want to train a dedicated model:

### 1. Dataset Format Example
Your dataset must follow the **LJSpeech format** inside a specific folder (e.g. `data/custom_voice/`):
```text
data/custom_voice/
├── metadata.csv
└── wavs/
    ├── sample_001.wav
    ├── sample_002.wav
    └── sample_003.wav
```
**`metadata.csv` Format**:
The CSV uses `|` as a delimiter and contains `id|transcript|normalized_transcript`:
```csv
sample_001|This is the first sentence.|This is the first sentence.
sample_002|The quick brown fox jumps.|The quick brown fox jumps.
```

### 2. Preprocessing Audio (Optional but Recommended)
1. Go to the **"3. Voice Training"** tab in the app.
2. Enter the path to your dataset folder (e.g., `data/custom_voice/`).
3. Click **Run Preprocessing**. This will read all files from the `wavs/` folder, apply `noisereduce`, trim silences using `librosa`, and apply gain normalization using `pydub`. 
4. The output will be saved in a new folder called `wavs_processed/`. If you want to train on these, rename `wavs_processed/` to `wavs/` (and backup the old one).

### 3. Launching the Training Job
1. Provide the absolute or relative path to your configured dataset in the app.
2. Select Batch Size (decrease if you encounter Out of Memory errors) and Epochs.
3. Accept the ethical consent.
4. The Streamlit UI will give you a background CLI command. Since training blocks UI threads and takes hours, open a new terminal with your virtual environment active and run the provided command:
   ```bash
   python training/trainer.py --dataset_path data/custom_voice/ --epochs 500 --batch_size 16
   ```
Models and checkpoints will be saved iteratively in `models/trained_models/`. You can view loss curves by running `tensorboard --logdir models/trained_models/`.
