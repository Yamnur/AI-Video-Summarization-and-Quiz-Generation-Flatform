from flask import Flask, render_template, request, send_file, jsonify
import os
import uuid
import json
from datetime import datetime
from faster_whisper import WhisperModel
import yt_dlp
import nltk

# Import your custom services
from services.transcribe import transcribe_youtube
from services.summarize import summarize_transcript
from services.quiz import generate_quiz_from_text

# ---------------------------
# 1. Initialize NLTK data
# ---------------------------
def download_nltk_data():
    """Download required NLTK data for text processing"""
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('averaged_perceptron_tagger', quiet=True)
    except Exception as e:
        print(f"Warning: Could not download NLTK data: {e}")

# Download NLTK data on startup
download_nltk_data()

# ---------------------------
# 2. Paths setup
# ---------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------
# 3. Initialize Flask
# ---------------------------
app = Flask(__name__)

# ---------------------------
# 4. Initialize Whisper Model once globally
# ---------------------------
def load_model():
    try:
        model = WhisperModel("Systran/faster-whisper-small.en", compute_type="float32")
        return model
    except Exception as e:
        print(f"Error loading Whisper model: {e}")
        # Fallback to default model
        return WhisperModel("small", compute_type="float32")

model = load_model()

# ---------------------------
# 5. Utility: Download Youtube audio as WAV
# ---------------------------
def download_youtube_audio(url, output_path_without_extension):
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': output_path_without_extension,  # EXTENSION added automatically by yt_dlp
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'wav',
            'preferredquality': '192',
        }],
        'keepvideo': False,  # Only keep the extracted audio wav
        'quiet': True,
        'nocheckcertificate': True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    # return path to .wav file (yt_dlp appends .wav)
    wav_path = output_path_without_extension + ".wav"
    if not os.path.isfile(wav_path):
        raise FileNotFoundError("Audio file was not downloaded correctly.")
    return wav_path

# ---------------------------
# 6. Transcribe audio using loaded model
# ---------------------------
def transcribe_audio(audio_path):
    try:
        segments, _info = model.transcribe(audio_path)
        transcript = " ".join([segment.text for segment in segments])
        return transcript, segments
    except Exception as e:
        print(f"Error transcribing audio: {e}")
        raise Exception(f"Transcription failed: {str(e)}")

# ---------------------------
# 7. Routes
# ---------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/process", methods=["POST"])
def process():
    youtube_url = request.form.get("youtube_url", "").strip()
    if not youtube_url:
        return render_template("index.html", error="Please paste a valid YouTube URL.")

    job_id = str(uuid.uuid4())[:8]
    try:
        # Step 1: Download audio
        output_base = os.path.join(UPLOAD_DIR, f"{job_id}_audio")
        audio_path = download_youtube_audio(youtube_url, output_base)

        # Step 2: Transcribe audio
        transcript, segments = transcribe_audio(audio_path)
        
        if not transcript or len(transcript.strip()) < 50:
            return render_template("index.html", error="Transcription failed or produced insufficient text. Please try with a different video.")

        # Step 3: Summarize transcript
        try:
            summary, bullet_points = summarize_transcript(transcript)
            if not summary:
                summary = "Summary could not be generated."
            if not bullet_points:
                bullet_points = ["No bullet points could be extracted."]
        except Exception as e:
            print(f"Summarization error: {e}")
            summary = "Summary could not be generated due to an error."
            bullet_points = ["No bullet points could be extracted."]

        # Step 4: Generate quiz from transcript
        try:
            quiz = generate_quiz_from_text(transcript, summary, bullet_points)
            if not quiz or not any(quiz.values()):
                quiz = {
                    "mcq": [{"question": "No MCQ questions could be generated.", "options": ["No options"], "answer": "No answer"}],
                    "fill_in_the_blanks": [{"question": "No fill-in-the-blank questions could be generated.", "answer": "No answer"}],
                    "true_false": [{"statement": "No true/false questions could be generated.", "answer": "No answer"}]
                }
        except Exception as e:
            print(f"Quiz generation error: {e}")
            quiz = {
                "mcq": [{"question": "Quiz generation failed due to an error.", "options": ["No options"], "answer": "No answer"}],
                "fill_in_the_blanks": [{"question": "Quiz generation failed due to an error.", "answer": "No answer"}],
                "true_false": [{"statement": "Quiz generation failed due to an error.", "answer": "No answer"}]
            }

        # Step 5: Save outputs
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_json_path = os.path.join(OUTPUT_DIR, f"{stamp}_{job_id}_result.json")
        out_txt_path = os.path.join(OUTPUT_DIR, f"{stamp}_{job_id}_notes.txt")

        payload = {
            "job_id": job_id,
            "youtube_url": youtube_url,
            "summary": summary,
            "bullet_points": bullet_points,
            "quiz": quiz,
            "segments": [{"start": seg.start, "end": seg.end, "text": seg.text} for seg in segments],
        }

        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        with open(out_txt_path, "w", encoding="utf-8") as f:
            f.write("=== SUMMARY ===\n")
            f.write(summary + "\n\n")
            f.write("=== BULLET POINTS ===\n")
            for bp in bullet_points:
                f.write(f"- {bp}\n")

            f.write("\n=== QUIZ (MCQ) ===\n")
            for i, q in enumerate(quiz["mcq"], 1):
                f.write(f"{i}. {q['question']}\n")
                for opt in q["options"]:
                    f.write(f"   - {opt}\n")
                f.write(f"   Answer: {q['answer']}\n\n")

            f.write("=== QUIZ (FILL) ===\n")
            for i, q in enumerate(quiz["fill_in_the_blanks"], 1):
                f.write(f"{i}. {q['question']}  (Answer: {q['answer']})\n")

            f.write("\n=== QUIZ (TRUE/FALSE) ===\n")
            for i, q in enumerate(quiz["true_false"], 1):
                f.write(f"{i}. {q['statement']}  (Answer: {q['answer']})\n")

        return render_template(
            "result.html",
            job_id=job_id,
            youtube_url=youtube_url,
            summary=summary,
            bullet_points=bullet_points,
            quiz=quiz,
            json_path=os.path.basename(out_json_path),
            txt_path=os.path.basename(out_txt_path),
        )

    except Exception as e:
        print(f"Process error: {e}")
        return render_template("index.html", error=f"Error: {str(e)}")

@app.route("/download/<path:filename>")
def download(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.isfile(path):
        return "File not found", 404
    return send_file(path, as_attachment=True)

@app.route("/api/health")
def health():
    return jsonify({"status": "ok"})

# ---------------------------
# 8. Run App
# ---------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
