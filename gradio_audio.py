from transformers import pipeline
import gradio as gr
import numpy as np
import librosa

# Load Whisper model
asr = pipeline("automatic-speech-recognition", model="openai/whisper-tiny")

def transcribe_audio(audio_data):
    if audio_data is None:
        return "No audio received!"
        
    waveform, sample_rate = audio_data
    
    # Convert to mono 16kHz for Whisper
    y = librosa.resample(np.array(waveform, dtype=float), orig_sr=sample_rate, target_sr=16000)
    
    result = asr({"array": y, "sampling_rate": 16000})
    return f"Transcription:\n{result['text']}"

iface = gr.Interface(
    fn=transcribe_audio,
    inputs=gr.Audio(type="numpy"),
    outputs="text",
    title="Speech to Text (Stable)",
    description="Upload a short audio (try <30 sec first)."
)

iface.launch()
