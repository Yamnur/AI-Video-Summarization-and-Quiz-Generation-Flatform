from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import math

# You can change this to another summarization model if desired
MODEL_NAME = 'google/pegasus-xsum'

_tokenizer = None
_model = None
_summarizer = None

def _get_summarizer():
    global _tokenizer, _model, _summarizer
    if _summarizer is None:
        try:
            _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            _model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
            _summarizer = pipeline('summarization', model=_model, tokenizer=_tokenizer)
        except Exception as e:
            print(f"Error loading summarization model: {e}")
            return None
    return _summarizer

def chunk_text(text, max_tokens=900):
    # naive chunker by sentence length
    words = text.split()
    chunks, cur = [], []
    for w in words:
        cur.append(w)
        if len(cur) >= max_tokens:
            chunks.append(' '.join(cur))
            cur = []
    if cur:
        chunks.append(' '.join(cur))
    return chunks

def summarize_transcript(transcript: str) -> tuple[str, list]:
    try:
        if not transcript or len(transcript.strip()) < 50:
            return "Insufficient text for summarization.", ["No bullet points available."]
        
        summarizer = _get_summarizer()
        if summarizer is None:
            # Fallback: simple summarization
            sentences = transcript.split('.')
            summary = '. '.join(sentences[:3]) + '.'
            bullets = [s.strip() for s in sentences[:5] if len(s.strip()) > 20]
            return summary, bullets[:10]
        
        chunks = chunk_text(transcript, max_tokens=900)
        summaries = []
        bullets = []
        
        for ch in chunks:
            try:
                out = summarizer(ch, max_length=128, min_length=32, do_sample=False)[0]['summary_text']
                summaries.append(out)
                # simple bullet splitting
                for part in out.split('. '):
                    p = part.strip().strip('.')
                    if len(p) > 10:
                        bullets.append(p)
            except Exception as e:
                print(f"Error summarizing chunk: {e}")
                # Add chunk as summary if summarization fails
                summaries.append(ch[:200] + "...")
        
        if not summaries:
            # Fallback if no summaries were generated
            summary = transcript[:500] + "..." if len(transcript) > 500 else transcript
            bullets = [transcript[:100] + "..."]
        else:
            merged_summary = ' '.join(summaries)
            # Deduplicate bullets
            seen = set()
            unique_bullets = []
            for b in bullets:
                key = b.lower()
                if key not in seen:
                    seen.add(key)
                    unique_bullets.append(b)
            
            return merged_summary, unique_bullets[:20]
        
        return summary, bullets[:20]
        
    except Exception as e:
        print(f"Error in summarize_transcript: {e}")
        # Return fallback summary
        if transcript:
            summary = transcript[:300] + "..." if len(transcript) > 300 else transcript
            bullets = [transcript[:100] + "..."]
        else:
            summary = "Summary could not be generated."
            bullets = ["No bullet points available."]
        
        return summary, bullets[:10]
