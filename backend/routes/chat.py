from fastapi import APIRouter
from pydantic import BaseModel

from services.rag_chain import RAGChain

router = APIRouter()

class ChatRequest(BaseModel):
    question : str

@router.post("/chat")
async def chat(request : ChatRequest):
    rag = RAGChain()
    response = rag.ask(request.question)
    return {"answer" : response}