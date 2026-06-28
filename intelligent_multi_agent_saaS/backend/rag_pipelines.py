# rag_pipeline.py

from typing import List, Dict


# ==========================================================
# Knowledge Base
# ==========================================================
DOCUMENTS = [
    "Replacement available within 7 days.",
    "Products are delivered within 3 to 5 business days.",
    "Warranty period is one year.",
    "Refunds are processed within 5 working days.",
    "Cash on delivery is available in selected locations.",
    "Orders can be cancelled before shipment.",
    "Customer support is available 24x7.",
    "Smart watches have a 6-month warranty."
]


# ==========================================================
# RAG Pipeline
# ==========================================================
class RAGPipeline:

    def __init__(self):
        self.documents = DOCUMENTS

    # ------------------------------------------------------
    # Retrieve relevant document
    # ------------------------------------------------------
    def retrieve(self, query: str) -> List[str]:

        query = query.lower()
        results = []

        for doc in self.documents:

            score = 0

            for word in query.split():

                if word in doc.lower():
                    score += 1

            if score > 0:
                results.append((score, doc))

        results.sort(reverse=True)

        retrieved_docs = [doc for score, doc in results]

        if len(retrieved_docs) == 0:
            retrieved_docs.append(
                "Sorry, no relevant information found."
            )

        return retrieved_docs

    # ------------------------------------------------------
    # Generate Answer
    # ------------------------------------------------------
    def generate_answer(
            self,
            query: str,
            contexts: List[str]
    ) -> Dict:

        answer = contexts[0]

        return {
            "query": query,
            "retrieved_context": contexts,
            "answer": answer
        }

    # ------------------------------------------------------
    # Complete RAG
    # ------------------------------------------------------
    def answer(self, query: str):

        contexts = self.retrieve(query)

        return self.generate_answer(
            query,
            contexts
        )


# ==========================================================
# Main
# ==========================================================
if __name__ == "__main__":

    rag = RAGPipeline()

    while True:

        print("\n==============================")
        query = input("Ask a question (type exit to quit): ")

        if query.lower() == "exit":
            break

        result = rag.answer(query)

        print("\nAnswer:")
        print(result["answer"])

        print("\nRetrieved Context:")
        for doc in result["retrieved_context"]:
            print("-", doc)