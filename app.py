from transformers import pipeline
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

app = FastAPI(title="Sentiment Analysis API")

#Request body, how the request will look like
class TextInput(BaseModel):
    text: str

@app.get("/")
def root():
    return {"message": "Sentiment Analysis API is running. Use POST /analyze"}
    
@app.post("/analyze")
def analysis_sentiment(input: TextInput):
    try:
        result = classifier(input.text)
        return{"text": input.text, "sentiment": result[0]['label'], "confidence": result[0]['score']}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

# to run this app use the following command in the terminal: 
# uvicorn app:app --reload
# print(result)


