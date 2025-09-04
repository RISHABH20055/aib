from transformers import pipeline
import gradio as gr
from src.transcriber import transcribe_audio
from src.summarizer import summarize_text
from src.qa_engine import answer_question
import os

# Create outputs folder if it doesn't exist
os.makedirs("outputs", exist_ok=True)

# Global variables to store transcript and summary
transcript_text = ""
summary_text = ""

# ------------------ Functions ------------------ #
def process_audio(audio_file_path):
    """
    Transcribe uploaded audio and store transcript globally.
    """
    global transcript_text
    if audio_file_path is None:
        return "No audio received!"
    
    transcript_text = transcribe_audio(audio_file_path)
    
    # Save transcript automatically
    with open("outputs/transcript_meeting1.txt", "w", encoding="utf-8") as f:
        f.write(transcript_text)
    
    return transcript_text

def summarize_transcript():
    """
    Summarize the stored transcript.
    """
    global summary_text
    if transcript_text:
        summary_text = summarize_text(transcript_text, min_length=50, max_length=200)
        
        # Save summary automatically
        with open("outputs/summary_meeting1.txt", "w", encoding="utf-8") as f:
            f.write(summary_text)
        
        return summary_text
    return "No transcript available. Please upload audio first."

def ask_question(question):
    """
    Answer a user question based on the summary.
    """
    if summary_text:
        return answer_question(summary_text, question)
    return "No summary available. Please summarize the audio first."

# ------------------ Gradio UI ------------------ #
with gr.Blocks() as demo:
    gr.Markdown("# 🎙 AI Meeting Assistant")

    # ------------------ Transcription Tab ------------------ #
    with gr.Tab("Transcribe Audio"):
        audio_input = gr.Audio(sources=["upload"], type="filepath", label="Upload Audio")
        transcribe_btn = gr.Button("Transcribe")
        transcript_output = gr.Textbox(label="Transcript", lines=10)
        transcribe_btn.click(fn=process_audio, inputs=audio_input, outputs=transcript_output)

    # ------------------ Summarization Tab ------------------ #
    with gr.Tab("Summarize"):
        summarize_btn = gr.Button("Summarize Transcript")
        summary_output = gr.Textbox(label="Summary", lines=10)
        summarize_btn.click(fn=summarize_transcript, outputs=summary_output)

    # ------------------ Q&A Tab ------------------ #
    with gr.Tab("Ask Questions"):
        question_input = gr.Textbox(label="Enter your question")
        answer_output = gr.Textbox(label="Answer", lines=5)
        ask_btn = gr.Button("Get Answer")
        ask_btn.click(fn=ask_question, inputs=question_input, outputs=answer_output)

    # ------------------ Footer ------------------ #
    gr.Markdown(
        """
        <hr>
        <p style="text-align:center; color: gray; font-size: 12px;">
        Developed by Rishabhh | Instagram: <a href="https://www.instagram.com/ya_sh5365" target="_blank">@ya_sh5365</a>
        </p>
        """,
        elem_id="footer"
    )

demo.launch()
