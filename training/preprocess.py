import os
import librosa
import soundfile as sf
import noisereduce as nr
from pydub import AudioSegment

def reduce_noise(input_path, output_path):
    """
    Applies noise reduction to an audio file using noisereduce.
    """
    try:
        data, rate = librosa.load(input_path, sr=None)
        # Perform noise reduction
        reduced_noise = nr.reduce_noise(y=data, sr=rate, prop_decrease=0.8)
        sf.write(output_path, reduced_noise, rate)
        return True, "Noise reduction successful."
    except Exception as e:
        return False, f"Error in noise reduction: {str(e)}"

def trim_silence(input_path, output_path, top_db=30):
    """
    Trims leading and trailing silence from an audio file.
    """
    try:
        data, rate = librosa.load(input_path, sr=None)
        # Trim the silence
        trimmed_data, index = librosa.effects.trim(data, top_db=top_db)
        sf.write(output_path, trimmed_data, rate)
        return True, "Silence trimming successful."
    except Exception as e:
        return False, f"Error in trimming silence: {str(e)}"

def normalize_audio(input_path, output_path, target_dBFS=-20.0):
    """
    Normalizes the audio volume to a target dBFS.
    """
    try:
        audio = AudioSegment.from_file(input_path)
        change_in_dBFS = target_dBFS - audio.dBFS
        normalized_audio = audio.apply_gain(change_in_dBFS)
        normalized_audio.export(output_path, format="wav")
        return True, "Audio normalization successful."
    except Exception as e:
        return False, f"Error in normalizing audio: {str(e)}"

def preprocess_all(input_dir, output_dir):
    """
    Processes all WAV files in a directory: noise reduction -> trim -> normalize.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    results = []
    for file in os.listdir(input_dir):
        if file.lower().endswith('.wav'):
            file_path = os.path.join(input_dir, file)
            out_path = os.path.join(output_dir, file)
            
            # Chain the processing (overwrite same temp file or use memory)
            temp1 = out_path + "_temp1.wav"
            temp2 = out_path + "_temp2.wav"
            
            success, msg = reduce_noise(file_path, temp1)
            if success:
                success, msg = trim_silence(temp1, temp2)
                if success:
                    success, msg = normalize_audio(temp2, out_path)
            
            # Cleanup temp files
            if os.path.exists(temp1): os.remove(temp1)
            if os.path.exists(temp2): os.remove(temp2)
            
            if success:
                results.append(f"Successfully processed: {file}")
            else:
                results.append(f"Failed to process: {file} - {msg}")
                
    return results
