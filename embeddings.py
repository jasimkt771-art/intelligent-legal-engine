from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL_NAME

model = None                                  # module-level slot, empty until first use

def get_embedding_model():
    try:
        global model
        if model is None:
            model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return model                              # every caller gets the same object

    except Exception as e:
        print(
            f"Failed to load embedding model "
            f"(get_embedding_model[embeddings.py]):\n{e}"
        )
        raise