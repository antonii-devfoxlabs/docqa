"""A colleague's try: DocQA's documents, answered with LlamaIndex."""

import sys

from huggingface_hub.constants import HF_HUB_CACHE
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from local_model import LocalModel

from docqa.embed import MODEL
from docqa.generate import LOCAL_MODEL

question = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else LOCAL_MODEL

Settings.embed_model = HuggingFaceEmbedding(MODEL, cache_folder=HF_HUB_CACHE)
Settings.llm = LocalModel(name=name)

documents = SimpleDirectoryReader("../documents").load_data()
index = VectorStoreIndex.from_documents(documents)
engine = index.as_query_engine()
print(engine.query(question))
