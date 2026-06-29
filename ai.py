from google.colab import userdata
import re
import os
from bs4 import BeautifulSoup
import gradio as gr
import requests

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

if not userdata.get("GROQ_API_KEY"):
    raise ValueError("Please set the GROQ_API_KEY environment variable")

os.environ["GROQ_API_KEY"] = userdata.get('GROQ_API_KEY')

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
llm = ChatGroq(
    model="llama-3.3-70b-versatile", 
    temperature=0.1,
    api_key=os.environ.get("GROQ_API_KEY")
)

def fetch_adw_data(common_name):
    search_url = "https://animaldiversity.org/search/"
    
    # UPGRADE: Added mock browser headers to prevent getting blocked/rejected by ADW
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    
    try:
        response = requests.get(search_url, params={"q": common_name, "feature": "INFORMATION"}, headers=headers, timeout=10)
        if response.status_code != 200:
            return None, f"Unable to reach ADW servers. Status Code: {response.status_code}"
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        account_link = None
        for link in soup.find_all('a', href=True):
            if "/accounts/" in link['href']:
                if len(re.findall(r'/', link['href'])) >= 3:
                    account_link = link['href']
                    break
        
        if not account_link:
            return None, f"Could not map '{common_name}' to a scientific profile on ADW."
        
        if account_link.startswith("/"):
            account_link = f"https://animaldiversity.org{account_link}"
            
        profile_response = requests.get(account_link, headers=headers, timeout=10)
        profile_soup = BeautifulSoup(profile_response.text, 'html.parser')
        
        content_div = profile_soup.find('div', id='content') or profile_soup.find('body')
        raw_text = content_div.get_text(separator="\n")
        
        scientific_name = account_link.split("/accounts/")[-1].replace("/", "").replace("_", " ")
        return raw_text, scientific_name
        
    except Exception as e:
        return None, f"An operational error occurred during network lookup: {str(e)}"

def animal_expert_rag(animal_query, specific_question):
    # UPGRADE: Wrapped entire executor in a diagnostic try-except block 
    # to catch and display any unexpected runtime errors (e.g., API limits, missing packages)
    try:
        if not animal_query.strip() or not specific_question.strip():
            return "⚠️ Please fill out both input fields before querying."

        # Step 1: Live network lookup and scientific name translation
        raw_text, info_or_error = fetch_adw_data(animal_query)
        if not raw_text:
            return f"❌ {info_or_error}"
            
        scientific_name = info_or_error
        
        # Step 2: Clean and chunk text arrays in RAM
        doc = Document(page_content=raw_text, metadata={"source": "ADW", "species": scientific_name})
        chunks = text_splitter.split_documents([doc])
        
        if not chunks:
            return "❌ Document was retrieved but context text parsing yielded zero processable text chunks."
        
        # Step 3: Instantiate temporary local FAISS Index in RAM
        vector_store = FAISS.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever(search_kwargs={"k": 4})
        
        # Step 4: Run the LLM Synthesis via an Explicit LCEL Pipeline
        system_prompt = (
            f"You are an expert zoological assistant analyzing data for the species: {scientific_name}.\n"
            "Answer the user's question accurately using ONLY the provided context extracted live from Animal Diversity Web. "
            "Maintain high scientific integrity, utilize professional structuring, and keep it digestible.\n\n"
            "Context:\n{context}"
        )
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])
        
        # 1. Fetch the document chunks explicitly from FAISS out of the pipe chain
        retrieved_docs = retriever.get_relevant_documents(specific_question)
        
        # 2. Join the contents cleanly into a string
        formatted_context = "\n\n".join(doc.page_content for doc in retrieved_docs)
        
        # 3. Direct invocation bypassing pipe mapping issues completely
        chain_input = {
            "context": formatted_context,
            "input": specific_question
        }
        
        response = (prompt | llm).invoke(chain_input)
        
        return """**Resolved Scientific Match:** *{scientific_name}*\n\n{response.content}"""
        
    except Exception as runtime_error:
        # Instead of a crash, expose the exact internal breakdown directly to the UI panel
        return """**Runtime Exception Encountered:**\n```text\n{str(runtime_error)}\n```\nPlease check your console logs or verify your GROQ_API_KEY value."""

with gr.Blocks(theme="default") as demo:
    gr.Markdown("# Animus -- Animal RAG Engine")
    gr.Markdown("""
    Enter the animal name and ask what you are curious about them. 
    The application dynamically identifies the scientific page, scrapes ADW, splits, constructs a **FAISS vector collection** entirely in memory, and responds to your query.
    
    Have Fun Using **Animus**.
    """
    )
    
    with gr.Row():
        animal_input = gr.Textbox(label="1. Common Animal Name", placeholder="e.g., Lion, Emperor Penguin, Honeybee, Wolf")
        question_input = gr.Textbox(label="2. Your Question", placeholder="e.g., What are their primary social behaviors?")
        
    submit_btn = gr.Button("Query Live Ecosystem", variant="primary")
    output_box = gr.Textbox(label="Response Profile", lines=6)
    
    submit_btn.click(
        fn=animal_expert_rag, 
        inputs=[animal_input, question_input], 
        outputs=output_box
    )
demo.launch(debug=True)