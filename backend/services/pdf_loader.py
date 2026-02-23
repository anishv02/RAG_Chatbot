from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List
from langchain_core.documents import Document

class PDFLoaderServices:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chuk_size = chunk_size
        self.chunk_overlap = chunk_overlap


    def load_and_split(self, file_path:str) -> List[Document]:
        """
        Loads a PDF file and splits it into chunks.
        """
        loader = PyPDFLoader(file_path)
        documents = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chuk_size,
            chunk_overlap=self.chunk_overlap
        )

        split_docs = text_splitter.split_documents(documents)

        return split_docs
