import os
import uuid
import chromadb
from sentence_transformers import SentenceTransformer

# Initialize ChromaDB client in persistent mode
CHROMA_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.chroma_db")
client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

# Using a lightweight local embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

class LocalEmbeddingFunction(chromadb.EmbeddingFunction):
    def __call__(self, input: list[str]) -> list[list[float]]:
        embeddings = model.encode(input)
        return embeddings.tolist()

# Get or create the symptom collection
collection = client.get_or_create_collection(
    name="symptom_knowledge_base",
    embedding_function=LocalEmbeddingFunction()
)

# Seed the database with some verified clinical triage protocols for caregivers
def seed_knowledge_base():
    if collection.count() == 0:
        docs = [
            "If the patient has a sudden high fever (above 103 F) and confusion, this is a medical emergency. Call emergency services immediately. Keep the patient hydrated if they can swallow, and use cold compresses.",
            "For mild fever (under 101 F) with no other severe symptoms, monitor the patient closely, offer clear fluids, and administer prescribed antipyretics like Paracetamol. Contact your doctor if it persists for more than 48 hours.",
            "If the patient is experiencing sudden chest pain, shortness of breath, or pain radiating to the left arm or jaw, this could be a heart attack. Call emergency services (ambulance) immediately and do not wait.",
            "For acute confusion or sudden delirium in an elderly patient without fever, check for signs of a urinary tract infection (UTI) or dehydration. Contact the primary care physician for a urine test.",
            "If the patient has a minor skin tear or scrape, clean the area gently with mild soap and water, pat dry, and apply a sterile dressing. Monitor for redness or pus which indicates infection.",
            "If the patient is experiencing worsening shortness of breath while lying flat (orthopnea), elevate their head with pillows. This may indicate worsening heart failure. Contact their cardiologist."
        ]
        
        ids = [str(uuid.uuid4()) for _ in docs]
        
        collection.add(
            documents=docs,
            ids=ids
        )

# Seed on import
seed_knowledge_base()

def query_symptom(query_text: str, n_results: int = 1) -> dict:
    """
    Query the vector database for the most relevant triage guideline based on the caregiver's input.
    """
    results = collection.query(
        query_texts=[query_text],
        n_results=n_results
    )
    
    if results and results['documents'] and results['documents'][0]:
        best_match = results['documents'][0][0]
        distance = results['distances'][0][0]
        
        if distance > 1.2:
            return {
                "triage_advice": "I could not find a specific verified protocol for these symptoms in our knowledge base. Please contact your healthcare provider or emergency services if you are concerned.",
                "confidence": "low"
            }
            
        return {
            "triage_advice": best_match,
            "confidence": "high" if distance < 0.8 else "medium"
        }
    
    return {
        "triage_advice": "No matching protocols found. Please consult a clinician.",
        "confidence": "low"
    }
