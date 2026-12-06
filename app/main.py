from fastapi import FastAPI

app=FastAPI(
    title="MediDocAI",
    description="Clinical knowledge and Document Intelligence Assistant",
    version="1.0.0"
)

@app.get("/")
def home():
    return {
        "message": "Welcome to MediDocAI!",
        "status": "Backend is running successfully"
    }

@app.get("/health")
def health_check():
    return {
        "status": "Healthy",
        "application": "MediDocAI",
        "message": "The application is running smoothly."
    }