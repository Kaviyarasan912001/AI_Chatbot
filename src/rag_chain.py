from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv
import os

load_dotenv()

def build_rag_chain(vectorstore):
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    def smart_answer(question):
        docs = retriever.invoke(question)
        context = format_docs(docs)

        if len(context.strip()) < 50:
            response = llm.invoke(question)
            return response.content

        prompt = PromptTemplate.from_template("""You are a helpful assistant. Use the context below to answer the question.
If the context doesn't have enough information, answer from your own knowledge and mention it.

Context from document:
{context}

Question: {question}

Answer:""")

        chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )
        return chain.invoke(question)

    return smart_answer