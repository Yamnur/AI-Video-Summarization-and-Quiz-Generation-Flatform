# AI Video Summarization, Notes & Quiz Generation (YouTube Supported)

A Flask web app that:
1. Accepts a YouTube link
2. Downloads audio (server-side) with `yt-dlp`
3. Transcribes speech with `faster-whisper`
4. Summarizes transcript with a HuggingFace model
5. Auto-generates a quiz (MCQ + Fill-in-the-Blanks + True/False)
6. Shows results in UI and lets you download JSON/TXT

> This code is designed to run locally on your GPU/CPU. For best results, use a machine with a GPU and install CUDA-enabled PyTorch.

## Quick Start

### Option 1: Automatic Setup (Recommended)
```bash
# 1) Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Run the setup script (installs dependencies and downloads NLTK data)
python setup.py

# 3) Run the app
python app.py

# 4) Open in browser
http://127.0.0.1:5000/
```

### Option 2: Manual Setup
```bash
# 1) Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install requirements
pip install -r requirements.txt

# 3) Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('averaged_perceptron_tagger')"

# 4) Run the app
python app.py

# 5) Open in browser
http://127.0.0.1:5000/
```

## Testing

To verify that the app is working correctly, run the test script:
```bash
python test_app.py
```

This will test both the summarization and quiz generation functions.

## Recent Fixes

The app has been updated with the following improvements:

1. **NLTK Data Download**: Automatic download of required NLTK data (punkt, stopwords, etc.)
2. **Error Handling**: Better error handling for transcription, summarization, and quiz generation
3. **Fallback Mechanisms**: If any component fails, the app provides fallback content instead of crashing
4. **Input Validation**: Checks for sufficient text length before processing
5. **Robust Quiz Generation**: Improved quiz generation with better edge case handling

## Models Used

- **ASR**: `faster-whisper` (defaults to model size `small` – changeable in `services/transcribe.py`)
- **Summarization**: `google/pegasus-xsum` (can be changed in `services/summarize.py`)
- **Quiz generation**: Lightweight keyword and sentence-based heuristics using scikit-learn TF-IDF.
  - Produces MCQs using other keywords as distractors.
  - Produces Fill-in-the-Blanks by masking key terms.
  - Produces True/False by flipping factual-sounding sentences.

> You can swap in a question-generation model later if desired.

## Troubleshooting

### Common Issues:

1. **NLTK Data Missing**: Run `python setup.py` to automatically download required NLTK data
2. **Model Download Issues**: The app will automatically download models on first run. Ensure you have a stable internet connection.
3. **Insufficient Text**: If the video has poor audio quality or is too short, the app will show an error message.
4. **Memory Issues**: For long videos, consider using a machine with more RAM or processing shorter videos.

### Error Messages:

- "Transcription failed or produced insufficient text": Try a different video with clearer audio
- "Summary could not be generated": The app will still generate a quiz using the available text
- "Quiz generation failed": The app will provide fallback quiz questions

## Notes

- Large/long videos are chunked; summarization is run per chunk then merged.
- Outputs are saved to `outputs/` as JSON and TXT (notes + quiz).
- This is a reference implementation meant to be understandable and hackable for a college project.
- The app now includes comprehensive error handling and fallback mechanisms for better reliability.
