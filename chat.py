import os
from typing import List

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.load import dumps, loads
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore

load_dotenv()
llm = ChatOpenAI(model="gpt-5-mini", temperature=1)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_db = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning_vectors",
    embedding=embeddings,
)


# rrf(reciporcal rank fusion)
def rrf_rank_documents(
    results_list: list[list[Document]], k: int = 60
) -> list[Document]:
    fused_scores = {}

    for docs in results_list:
        for rank, doc in enumerate(docs):
            doc_str = dumps(doc)
            fused_scores.setdefault(doc_str, 0)
            fused_scores[doc_str] += 1 / (rank + k)

    reranked = [
        loads(doc_str)
        for doc_str, _ in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    ]
    return reranked


query_expansion_prompt = ChatPromptTemplate.from_template(
    """
Generate 3 different search queries that would help answer the following question.
Return each query on a new line.

Question:
{question}
"""
)

query_expansion_chain = query_expansion_prompt | llm | StrOutputParser()

answer_prompt = ChatPromptTemplate.from_template(
    """
You are a helpful AI assistant.
Answer the user's question using ONLY the context below.

Context:
{context}

Question:
{question}
"""
)

answer_chain = answer_prompt | llm | StrOutputParser()




def run_rag(query: str):
    # ---- STEP 1: QUERY EXPANSION ----
    expanded = query_expansion_chain.invoke({"question": query})
    expanded_queries = [query] + expanded.split("\n")[:2]

    # ---- STEP 2: MULTI-RETRIEVAL ----
    all_results = []
    for q in expanded_queries:
        docs = vector_db.similarity_search(q, k=5)
        all_results.append(docs)

    # ---- STEP 3: RRF MERGING ----
    fused_docs = rrf_rank_documents(all_results)

    # ---- STEP 4: CONTEXT BUILDING ----
    context = "\n\n".join(
        f"Page Content: {doc.page_content}\n"
        f"Page Number: {doc.metadata.get('page_label', 'N/A')}\n"
        f"Source: {doc.metadata.get('source', 'N/A')}"
        for doc in fused_docs[:5]
    )

    
    answer = answer_chain.invoke({"context": context, "question": query})

    return answer



if __name__ == "__main__":
    query = input("> ")
    response = run_rag(query)
    print(f"\n: ⛹🏻‍♀️⛹🏻{response}")
