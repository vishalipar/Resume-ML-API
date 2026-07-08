from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI()

print("Loading SentenceTransformer model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model Loaded Successfully!")

class MatchRequest(BaseModel):
    jd_text: str
    resume_text: str


@app.get("/")
def home():
    return {"message": "Resume Matching API is running."}


@app.post("/match-score/")
def match_score(request: MatchRequest):

    jd_embedding = model.encode(request.jd_text)

    resume_embedding = model.encode(request.resume_text)

    score = cosine_similarity(
        [jd_embedding],
        [resume_embedding]
    )[0][0] * 100

    return {
        "score": round(float(score), 2)
    }