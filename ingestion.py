import os

from dotenv import load_dotenv
from google import genai
from langchain_community.document_loaders import TextLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import (CharacterTextSplitter,
                                      RecursiveCharacterTextSplitter)

load_dotenv()

if __name__ == "__main__":
    print("Ingesting...")
    # print(os.environ['PINECONE_API_KEY'])
    loader = TextLoader(
        "/Users/jonathanhuang/Documents/GitHub/langchain-course/mediumblog1.txt",
        encoding="UTF-8",
    )
    document = loader.load()

    print("splitting...")
    # text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    texts = text_splitter.split_documents(document)
    print(f"created {len(texts)} chunks")

    # embeddings = OpenAIEmbeddings(openai_api_key=os.environ.get("OPENAI_API_KEY"))
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",  # The current supported model
        # output_dimensionality=3072,
        google_api_key=os.environ.get("GOOGLE_API_KEY"),
    )
    print("ingesting...")
    PineconeVectorStore.from_documents(
        texts, embeddings, index_name=os.environ["INDEX_NAME"]
    )
    print("finish")
