import os
import yt_dlp
from faster_whisper import WhisperModel

# Path where outputs will be saved
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def transcribe_youtube(youtube_url, job_id="job"):
    """
    Download audio from YouTube and transcribe it using faster-whisper.
    """
    # Download audio with yt_dlp
    ydl_opts = {
        "format": "bestaudio/best",
        "ffmpeg_location": r"C:\ffmpeg\bin",  # ✅ Path to ffmpeg
        "outtmpl": os.path.join(OUTPUT_DIR, f"{job_id}.%(ext)s"),
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "192",
        }],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=True)
        audio_path = ydl.prepare_filename(info).replace(".webm", ".mp3")

    # Transcribe with faster-whisper
    model = WhisperModel("small")  # You can change to "medium" or "large" if GPU is available
    segments, info = model.transcribe(audio_path)

    transcript = ""
    segment_list = []
    for seg in segments:
        transcript += seg.text + " "
        segment_list.append({
            "id": seg.id,
            "start": seg.start,
            "end": seg.end,
            "text": seg.text
        })

    return transcript.strip(), segment_list
