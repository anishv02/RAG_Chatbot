from langchain_community.embeddings import OllamaEmbeddings


class EmbeddingService:
    def __init__(self, model_name : str = "nomic-embed-text"):
        self.model_name = model_name
        self.embeddings = OllamaEmbeddings(model = self.model_name)

    def get_embeddings(self):
        """
        Returns the embedding object to be used by vector stores.
        """

        return self.embeddings   