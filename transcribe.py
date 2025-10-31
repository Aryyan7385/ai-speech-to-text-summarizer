import whisper
import os

def transcribe_audio(file_path):
    """
    Transcribes the given audio file using OpenAI's Whisper model.
    """
    
    # Check if the file exists
    if not os.path.exists(file_path):
        return "Error: Audio file not found."

    print("Loading Whisper model (base)...")
    try:
        # Using the 'base' model for a good balance of speed and accuracy
        model = whisper.load_model("base")
        
        print(f"Transcribing audio file: {file_path}")
        result = model.transcribe(file_path)
        
        print("Transcription complete.")
        return result["text"]
        
    except Exception as e:
        return f"Error during transcription: {e}"