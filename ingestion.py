import os
from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import  CharacterTextSplitter

load_dotenv()

if __name__ == '__main__':
    print("Ingesting...")

    loader = UnstructuredLoader(
        file_path="mediumblog1.txt",
        chunking_strategy="basic",
        max_characters=1000000
    )

    document = loader.load()\
    
    print("splitting...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(document)
    print(f"created {len(texts)} chunks")

    print("ingesting...")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        output_dimensionality=1536
    )

    PineconeVectorStore.from_documents(
        texts, embeddings, index_name=os.environ["INDEX_NAME"]
    )

    print("finished")

    # for text in text_splitter:
    #     geminiEmbedder = GoogleGenerativeAIEmbeddings(
    #         model="gemini-embedding-001",
    #         output_dimensionality=1536,
    #     )
    #     geminiEmbedder.embed_documents(texts=text, )