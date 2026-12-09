from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma 
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage 

load_dotenv()

persistant_directory = "db/chroma_db"  # vector database

#embedding model
embedding_model = HuggingFaceEmbeddings(model = "sentence-transformers/all-MiniLM-L6-v2")

db = Chroma(
    persist_directory = persistant_directory,
    embedding_function = embedding_model,
    collection_metadata = {"hnsw:space": "cosine"} # algorithm used by retrieval model to find the nearest neighbors (cosine similarity, euclidean distance, etc.)
)



#model 
model = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash", 
    temperature = 0.2
)

#store conversations as messages
chat_history = []

def ask_question(user_question):
    print(f"\n --- your question is : {user_question} ---")

    #step 1: make the question clear using conversation history
    if chat_history:
        # Ask Ai to make the question standalone
        messages = [
                SystemMessage(content = "Given the chat history, rewrite the new question to be standalone and searchable. just return the rewritten question.")
                ] + chat_history + [ HumanMessage(content = f" New question: {user_question}") ]
                
        #invoke the model with the combined input and the retrieved documents
        #response = model.invoke(messages)
        #search_question = response.content.strip()
        response = model.invoke(messages)

        if isinstance(response.content, list):
            raw_text = "".join(
            block["text"] for block in response.content if isinstance(block, dict) and "text" in block
            )
        else:
            raw_text = response.content

        search_question = raw_text.strip()

        print(f" Searching for: {search_question}")

    else:
        search_question = user_question

    # step-2: find relevant docs
    #retrieving the most relevant documents from the vector store
    retriever = db.as_retriever(search_kwargs = {"k": 5})  # number of documents to retrieve

    #retrieving the most relevant documents from the vector store
    relevant_docs = retriever.invoke(search_question)

    print(f" found {len(relevant_docs)} relevant documents:")
    for i, doc in enumerate(relevant_docs, 1):
        #show first 2 items of each document
        lines = doc.page_content.split('\n')[:2]
        preview = '\n'.join(lines)
        print(f" Doc {i}: {preview}...")

    #step-3: create final prompt
    # combine the query and the relevant document contents and send it to the LLM for generating an answer  
    combined_input = f"""Based on the following documents, please answer this question: {search_question}

    Documents:
        {chr(10).join([doc.page_content for doc in relevant_docs])}

        please provide a clear helpful answer using only the information from these documents.
        If you can't find the answer in the documents, say " I don't have enough information to answer the question from the provided documents."
        """

    #step-4 : get the answer
    messages = [
        SystemMessage(content = "you are a helpful assistant that answers questions based on provided documents and conversation history.")
        ] + chat_history + [ HumanMessage(content = combined_input) ]

    result = model.invoke(messages)
    answer = result.content 

    #step-5: remember this conversation
    chat_history.append(HumanMessage(content = user_question))
    chat_history.append(AIMessage(content = answer))

    print(f"Answer: {answer}")
    return answer                    

#simple chat loop
def start_chat():
    print("Ask me questions! or Type 'Thank you' to exit.")

    while True:
        question = input("Hey!🙂 How can I help you:")

        if question.lower() == 'thank you':
            print("Bye👋 Bye👋! Have a nice day!😎")
            break

        ask_question(question)


start_chat()