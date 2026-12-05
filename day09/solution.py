import math
import re
from collections import Counter

CORPUS = [
    ("refund my payment please charge", "billing"),
    ("payment failed card charge declined", "billing"),
    ("where is my package shipping delay", "shipping"),
    ("package not delivered shipping late", "shipping"),
]

def tokenize(text):
    """Lowercase, split on non-alphanumeric characters; return list of tokens."""
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]

def tfidf(doc, corpus_texts):
    """Return {term: round(tf*idf, 4)} for terms in doc, terms sorted.
    tf = count/total_tokens; idf = log((1+N)/(1+df)) + 1 over corpus_texts."""
    tokens = tokenize(doc)
    if not tokens:
        return {}
    total = len(tokens)
    counts = Counter(tokens)
    n = len(corpus_texts)
    corpus_sets = [set(tokenize(t)) for t in corpus_texts]
    result = {}
    for term in sorted(counts):
        df = sum(1 for s in corpus_sets if term in s)
        idf = math.log((1 + n) / (1 + df)) + 1
        result[term] = round((counts[term] / total) * idf, 4)
    return result

def cosine(a, b):
    """Cosine similarity of two tf-idf dict vectors, round(.,4); 0.0 if either is empty."""
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return round(dot / (na * nb), 4)

def classify(doc, labeled_corpus):
    """Nearest-centroid-style: return the label of the corpus text with the highest
    cosine similarity to doc; break ties by the alphabetically smallest label."""
    corpus_texts = [text for text, _ in labeled_corpus]
    doc_vec = tfidf(doc, corpus_texts)
    best_label = None
    best_score = None
    for text, label in labeled_corpus:
        score = cosine(doc_vec, tfidf(text, corpus_texts))
        if (best_score is None or score > best_score
                or (score == best_score and label < best_label)):
            best_score = score
            best_label = label
    return best_label
