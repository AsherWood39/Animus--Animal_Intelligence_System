import re
import os
import requests

from dotenv import load_dotenv
from bs4 import BeautifulSoup

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("Please set the GROQ_API_KEY in the .env file.")

# Initialize AI components once
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100
)

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.1,
    api_key=GROQ_API_KEY
)


def fetch_adw_data(common_name):
    search_url = "https://animaldiversity.org/search/"

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    try:
        response = requests.get(
            search_url,
            params={
                "q": common_name,
                "feature": "INFORMATION"
            },
            headers=headers,
            timeout=10
        )

        if response.status_code != 200:
            return None, f"Unable to reach ADW servers. Status Code: {response.status_code}"

        soup = BeautifulSoup(response.text, "html.parser")

        account_link = None

        for link in soup.find_all("a", href=True):
            if "/accounts/" in link["href"]:
                if len(re.findall(r"/", link["href"])) >= 3:
                    account_link = link["href"]
                    break

        if not account_link:
            return None, f"Could not map '{common_name}' to a scientific profile on ADW."

        if account_link.startswith("/"):
            account_link = f"https://animaldiversity.org{account_link}"

        profile_response = requests.get(
            account_link,
            headers=headers,
            timeout=10
        )

        profile_soup = BeautifulSoup(
            profile_response.text,
            "html.parser"
        )

        content_div = (
            profile_soup.find("div", id="content")
            or profile_soup.find("body")
        )

        raw_text = content_div.get_text(separator="\n")

        scientific_name = (
            account_link
            .split("/accounts/")[-1]
            .replace("/", "")
            .replace("_", " ")
        )

        return raw_text, scientific_name

    except Exception as e:
        return None, f"An operational error occurred during network lookup: {str(e)}"


def animal_expert_rag(animal_query, specific_question):

    try:

        if not animal_query.strip() or not specific_question.strip():
            return {
                "success": False,
                "message": "Please fill out both input fields."
            }

        # Step 1: Live network lookup
        raw_text, info_or_error = fetch_adw_data(animal_query)

        if not raw_text:
            return {
                "success": False,
                "message": info_or_error
            }

        scientific_name = info_or_error

        # Step 2: Chunk document
        doc = Document(
            page_content=raw_text,
            metadata={
                "source": "ADW",
                "species": scientific_name
            }
        )

        chunks = text_splitter.split_documents([doc])

        if not chunks:
            return {
                "success": False,
                "message": "Document retrieved but no text chunks could be created."
            }

        # Step 3: Create temporary FAISS vector store
        vector_store = FAISS.from_documents(
            chunks,
            embeddings
        )

        retriever = vector_store.as_retriever(
            search_kwargs={"k": 4}
        )

        # Step 4: Prompt
        system_prompt = (
            f"You are an expert zoological assistant analyzing data for the species: {scientific_name}.\n"
            "Answer the user's question accurately using ONLY the provided context extracted live from Animal Diversity Web. "
            "Maintain high scientific integrity, utilize professional structuring, and keep it digestible.\n\n"
            "Context:\n{context}"
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}")
        ])

        # Step 5: Retrieve relevant chunks
        retrieved_docs = retriever.get_relevant_documents(
            specific_question
        )

        formatted_context = "\n\n".join(
            doc.page_content
            for doc in retrieved_docs
        )

        chain_input = {
            "context": formatted_context,
            "input": specific_question
        }

        response = (prompt | llm).invoke(chain_input)

        return {
            "success": True,
            "animal": animal_query,
            "scientific_name": scientific_name,
            "answer": response.content
        }

    except Exception as runtime_error:

        return {
            "success": False,
            "message": str(runtime_error)
        }