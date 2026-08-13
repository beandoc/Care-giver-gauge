import re
import math

# Verified clinical triage protocols for caregivers
docs = [
    "If the patient has a sudden high fever (above 103 F) and confusion, this is a medical emergency. Call emergency services immediately. Keep the patient hydrated if they can swallow, and use cold compresses.",
    "For mild fever (under 101 F) with no other severe symptoms, monitor the patient closely, offer clear fluids, and administer prescribed antipyretics like Paracetamol. Contact your doctor if it persists for more than 48 hours.",
    "If the patient is experiencing sudden chest pain, shortness of breath, or pain radiating to the left arm or jaw, this could be a heart attack. Call emergency services (ambulance) immediately and do not wait.",
    "For acute confusion or sudden delirium in an elderly patient without fever, check for signs of a urinary tract infection (UTI) or dehydration. Contact the primary care physician for a urine test.",
    "If the patient has a minor skin tear or scrape, clean the area gently with mild soap and water, pat dry, and apply a sterile dressing. Monitor for redness or pus which indicates infection.",
    "If the patient is experiencing worsening shortness of breath while lying flat (orthopnea), elevate their head with pillows. This may indicate worsening heart failure. Contact their cardiologist."
]

# Set of common English stop words to filter out before computing cosine similarity
STOP_WORDS = {
    "the", "is", "a", "and", "of", "to", "for", "in", "with", "if", "this", "or", 
    "it", "they", "can", "has", "have", "be", "your", "like", "do", "not", "an",
    "by", "at", "from", "on", "but", "as", "are", "was", "were", "been"
}

def get_tokens(text: str) -> list[str]:
    """Tokenize text to lowercase words and filter out common stop words."""
    words = re.findall(r'[a-z0-9]+', text.lower())
    return [w for w in words if w not in STOP_WORDS]

def cosine_similarity(query_tokens: list[str], doc_tokens: list[str]) -> float:
    """Calculate the cosine similarity between two bags of words represented by lists of tokens."""
    if not query_tokens or not doc_tokens:
        return 0.0
    
    q_freq = {}
    for t in query_tokens:
        q_freq[t] = q_freq.get(t, 0) + 1
        
    d_freq = {}
    for t in doc_tokens:
        d_freq[t] = d_freq.get(t, 0) + 1
        
    dot_product = 0.0
    for word, count in q_freq.items():
        if word in d_freq:
            dot_product += count * d_freq[word]
            
    q_norm = math.sqrt(sum(count ** 2 for count in q_freq.values()))
    d_norm = math.sqrt(sum(count ** 2 for count in d_freq.values()))
    
    if q_norm == 0 or d_norm == 0:
        return 0.0
        
    return dot_product / (q_norm * d_norm)

def query_symptom(query_text: str) -> dict:
    """
    Query the local knowledge base using a pure-Python cosine similarity match
    to find the most relevant clinical guideline.
    """
    query_tokens = get_tokens(query_text)
    
    best_doc = None
    best_score = -1.0
    
    for doc in docs:
        doc_tokens = get_tokens(doc)
        score = cosine_similarity(query_tokens, doc_tokens)
        if score > best_score:
            best_score = score
            best_doc = doc
            
    # Threshold checks for confidence mapping
    if best_score < 0.15 or best_doc is None:
        return {
            "triage_advice": "I could not find a specific verified protocol for these symptoms in our knowledge base. Please contact your healthcare provider or emergency services if you are concerned.",
            "confidence": "low"
        }
        
    confidence = "low"
    if best_score > 0.35:
        confidence = "high"
    elif best_score >= 0.15:
        confidence = "medium"
        
    return {
        "triage_advice": best_doc,
        "confidence": confidence
    }
