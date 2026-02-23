from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from services.embedding_service import EmbeddingService
from services.vector_service import VectorStoreService

class RAGChain:
    def __init__(self, model_name : str = "llama3"):
        self.llm = Ollama(model=model_name)

        embedding_service = EmbeddingService()
        embeddings = embedding_service.get_embeddings()

        vector_service = VectorStoreService(embeddings)
        self.retriever = vector_service.get_retriever(k=4)

        self.prompt = PromptTemplate(
            template="""
You are a helpful assistant.
Answer the question based ONLY on the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}

Answer:
""",
            input_variables=["context", "question"],
        )

        #Build Lcel Chain
        self.chain = (
            {
                "context" : self.retriever,
                "question" : RunnablePassthrough()
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
    def ask(self,question :str):
        return self.chain.invoke(question) 
       

