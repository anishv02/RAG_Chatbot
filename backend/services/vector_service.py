import os
from langchain_community.vectorstores import FAISS
from typing import Any, List

class VectorStoreService:
    def __init__(self, embeddings, persist_path : str = "vectorstore"):
        self.embeddings = embeddings
        self.persist_path = persist_path

        if not os.path.exists(self.persist_path):
            os.makedirs(self.persist_path)

    def create_vector_store(self, documents : List[Any]):
        """
        Create FAISS vector store from documents and save locally.
        """

        vector_store = FAISS.from_documents(documents, self.embeddings)
        vector_store.save_local(self.persist_path)

        return vector_store
    def load_vector_store(self):
        """
        Load existing FAISS vector store.
        """
        return FAISS.load_local(
            self.persist_path,
            self.embeddings,
            allow_dangerous_deserialization=True
        )        

    def get_retriever(self, k : int = 4):
        """
        Load vector store and return retriever.
        """
        vector_store = self.load_vector_store()
        return vector_store.as_retriever(search_kwargs={"k": k})   