from fastapi import APIRouter, UploadFile, File
import shutil
import os

from services.pdf_loader import PDFLoaderServices
from services.embedding_service import EmbeddingService
from services.vector_service import VectorStoreService

router = APIRouter()

UPLOAD_DIR = "data"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@router.post("/upload")
async def upload_pdf(file : UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    #Save uploaded file
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    #load and split PDF
    pdf_loader = PDFLoaderServices()
    docs = pdf_loader.load_and_split(file_path)

    #create embeddings
    embeddings = EmbeddingService().get_embeddings()

    #create vector store
    vector_service = VectorStoreService(embeddings)
    vector_service.create_vector_store(docs)

    return {"message": "PDF uploaded and vector store created successfully"}