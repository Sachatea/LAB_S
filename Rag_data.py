import os
import sys 
from dotenv import load_dotenv
from operator import itemgetter 
from langchain_core.prompts import PromptTemplate 
from langchain_core.runnables import RunnablePassthrough, RunnableParallel, RunnableLambda 
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import CSVLoader
from langchain_community.embeddings import HuggingFaceInstructEmbeddings

# 1. ЗАВАНТАЖЕННЯ ЗМІННИХ СЕРЕДОВИЩА: 
load_dotenv()

# --- Ініціалізація компонентів ---

# LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", 
    temperature=0.1,
    api_key="AIzaSyDlMjtGUCYcBYZW14MhklhB5-0shINnEn4" 
)

# Ініціалізація інструкторських вбудовувань
instructor_embeddings = HuggingFaceInstructEmbeddings(
    model_name="hkunlp/instructor-large"
)
vectordb_file_path = "faiss_index"

# --- Функції для бази даних ---
def create_vector_db():
    """Створює та зберігає векторну базу даних FAISS з CSV-файлу."""
    print("⏳ Створення векторної бази даних...")
    loader = CSVLoader(file_path='codebasics_faqs.csv', source_column="prompt")
    data = loader.load()
    vectordb = FAISS.from_documents(
        documents=data,
        embedding=instructor_embeddings
    )
    vectordb.save_local(vectordb_file_path)
    print(f"✅ Векторна база даних збережена у папку: {vectordb_file_path}")

# --- ФУНКЦІЯ LCEL RAG-ЛАНЦЮЖКА з джерелами ---
def get_rag_chain_with_sources():
    """Створює ланцюжок RAG, який повертає відповідь і знайдені документи."""
    print("⏳ Завантаження векторної бази даних...")
    try:
        vectordb = FAISS.load_local(
            vectordb_file_path, 
            instructor_embeddings, 
            allow_dangerous_deserialization=True
        )
    except Exception as e:
        print(f"❌ Помилка завантаження FAISS: {e}")
        sys.exit(1)

    retriever = vectordb.as_retriever(search_kwargs={"k": 3}) 
    print("✅ Векторна база даних завантажена. Пошук: K=3 (без порогу).")

    # 2. Визначення шаблону промпту
    prompt_template = """Given the following context and a question, generate an answer based on this context only.
    In the answer try to provide as much text as possible from "response" section in the source document context without making much changes.
    If the answer is not found in the context, kindly state "I don't know." Don't try to make up an answer.

    CONTEXT: {context}

    QUESTION: {question}"""

    PROMPT = PromptTemplate.from_template(prompt_template) # PromptTemplate ІМПОРТОВАНО

    # 3. Функція форматування контексту
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # 4. СТРУКТУРА LCEL: Використовуємо RunnableParallel та RunnableLambda.

    # 4а. Гілка для пошуку документів та підготовки (Вхід: "question")
    setup_and_retrieval = RunnableParallel(
        context_docs=retriever, 
        question=RunnablePassthrough() 
    )

    # 4б. Гілка для генерації відповіді 
    rag_chain_answer = (
        {
            "context": RunnableLambda(itemgetter("context_docs")) | RunnableLambda(format_docs), 
            "question": RunnableLambda(itemgetter("question")), 
        }
        | PROMPT
        | llm
        | StrOutputParser()
    )

    # 4в. Фінальний ланцюжок: об'єднання відповіді та джерел
    final_chain = setup_and_retrieval | RunnableParallel( 
        result=rag_chain_answer,
        source_documents=RunnableLambda(itemgetter("context_docs"))
    )

    return final_chain

# --- Виконання ---
if __name__ == "__main__":
    
    if not os.path.exists(vectordb_file_path):
        create_vector_db()
    else:
        print(f"📁 Папка '{vectordb_file_path}' вже існує. Пропускаємо створення DB.")
        
    chain = get_rag_chain_with_sources()
    
    query = "How do I enable Power Pivot before using it for the first time?"
    print(f"\n❓ Питання: {query}")
    
    response = chain.invoke(query)
    
    # Вивід результату
    print("\n💡 Відповідь:")
    print(response['result'])

    print("\n📚 ЗНАЙДЕНІ ДЖЕРЕЛА:")
    if response.get('source_documents'):
        for i, doc in enumerate(response['source_documents']):
            # Виводимо повний вміст знайденого документа
            print(f"--- Документ {i+1} ---")
            print(f"Джерело: {doc.metadata.get('source')} (рядок: {doc.metadata.get('row')})")
            print(f"Зміст:\n{doc.page_content}\n")
    else:
        print("Джерела не знайдено (можливо, score_threshold надто високий).")