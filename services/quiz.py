from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import minmax_scale
import re
import random
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

def _clean_text(t):
    t = re.sub(r'\s+', ' ', t)
    return t.strip()

def _top_keywords(text, k=20):
    try:
        stop = set(stopwords.words('english'))
        vect = TfidfVectorizer(max_features=2000, ngram_range=(1,2), stop_words='english')
        X = vect.fit_transform([text])
        scores = X.toarray()[0]
        terms = vect.get_feature_names_out()
        pairs = list(zip(terms, scores))
        pairs.sort(key=lambda x: x[1], reverse=True)
        # filter stop words and very short
        result = []
        for term, sc in pairs:
            w = term.strip()
            tokens = [t for t in w.split() if t.lower() not in stop]
            if any(len(t) > 2 for t in tokens):
                result.append((w, sc))
            if len(result) >= k:
                break
        return [w for w, _ in result]
    except Exception as e:
        print(f"Error extracting keywords: {e}")
        # Fallback: simple word extraction
        words = re.findall(r'\b\w+\b', text.lower())
        return list(set([w for w in words if len(w) > 3]))[:k]

def _make_fill_in_blanks(sentences, keywords, n=5):
    qs = []
    used = set()
    try:
        for s in sentences:
            for kw in keywords:
                if kw.lower() in s.lower() and kw.lower() not in used:
                    pattern = re.compile(re.escape(kw), re.IGNORECASE)
                    q = pattern.sub('____', s, count=1)
                    if q != s:
                        qs.append({'question': q, 'answer': kw})
                        used.add(kw.lower())
                        break
            if len(qs) >= n:
                break
    except Exception as e:
        print(f"Error creating fill-in-blanks: {e}")
    
    # If no questions were created, create simple ones
    if not qs and sentences:
        for i, s in enumerate(sentences[:n]):
            words = s.split()
            if len(words) > 5:
                # Replace a random word with blank
                idx = random.randint(0, len(words) - 1)
                answer = words[idx]
                words[idx] = '____'
                qs.append({'question': ' '.join(words), 'answer': answer})
    
    return qs

def _make_mcq(keywords, n=8):
    qs = []
    try:
        pool = keywords[:20] if keywords else ["concept", "topic", "subject", "theme"]
        for i, kw in enumerate(pool[:n]):
            # create distractors
            distractors = random.sample([p for p in pool if p != kw], k=min(3, max(1, len(pool)-1)))
            options = distractors + [kw]
            random.shuffle(options)
            qs.append({
                'question': f'Which of the following best matches a key concept in the lecture?',
                'options': options,
                'answer': kw
            })
    except Exception as e:
        print(f"Error creating MCQs: {e}")
        # Fallback questions
        qs = [{
            'question': 'What is the main topic discussed in this lecture?',
            'options': ['Topic A', 'Topic B', 'Topic C', 'Topic D'],
            'answer': 'Topic A'
        }]
    
    return qs

def _make_true_false(sentences, n=5):
    qs = []
    try:
        for s in sentences[:n]:
            # Flip a simple True/False by adding/removing a negation if possible
            if ' not ' in s.lower():
                stmt = s.replace(' not ', ' ', 1)
                ans = 'False'
            else:
                stmt = re.sub(r' is ', ' is not ', s, count=1, flags=re.IGNORECASE)
                if stmt == s:
                    stmt = s
                    ans = 'True'
                else:
                    ans = 'False'
            qs.append({'statement': stmt, 'answer': ans})
    except Exception as e:
        print(f"Error creating true/false questions: {e}")
        # Fallback questions
        qs = [{'statement': 'This lecture contains important information.', 'answer': 'True'}]
    
    return qs

def generate_quiz_from_text(transcript: str, summary: str, bullets: list):
    try:
        text = _clean_text(transcript if transcript else '')
        if not text and summary:
            text = summary
        if not text and bullets:
            text = ' '.join(bullets)
        
        if not text:
            # Return default quiz if no text available
            return {
                'mcq': [{'question': 'No content available for quiz generation.', 'options': ['No options'], 'answer': 'No answer'}],
                'fill_in_the_blanks': [{'question': 'No content available for quiz generation.', 'answer': 'No answer'}],
                'true_false': [{'statement': 'No content available for quiz generation.', 'answer': 'No answer'}]
            }
        
        sentences = [s for s in sent_tokenize(text) if len(s.split()) > 6]
        if not sentences:
            sentences = bullets if bullets else [text[:100] + "..."]
        
        if not sentences:
            sentences = ["This lecture covers important topics."]

        keywords = _top_keywords(text, k=25) if text else (bullets[:15] if bullets else ["topic", "lecture", "content"])
        if not keywords:
            keywords = ["important", "topic", "lecture", "content", "information"]
        
        fill = _make_fill_in_blanks(sentences, keywords, n=6)
        mcq = _make_mcq(keywords, n=10)
        tf = _make_true_false(sentences, n=6)

        return {
            'mcq': mcq,
            'fill_in_the_blanks': fill,
            'true_false': tf
        }
    except Exception as e:
        print(f"Error in generate_quiz_from_text: {e}")
        # Return default quiz structure
        return {
            'mcq': [{'question': 'Quiz generation failed. Please try again.', 'options': ['No options'], 'answer': 'No answer'}],
            'fill_in_the_blanks': [{'question': 'Quiz generation failed. Please try again.', 'answer': 'No answer'}],
            'true_false': [{'statement': 'Quiz generation failed. Please try again.', 'answer': 'No answer'}]
        }
