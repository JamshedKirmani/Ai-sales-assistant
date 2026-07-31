"""
RAG Pipeline.

Purpose: Combine the retriever and LLM engine, and use conversation history to handle
follow-up queries (such as "its price?", "its warranty?") correctly.
"""

try:
    from src.retriever import Retriever
    from src.llm_engine import LLMEngine
except ImportError:
    from retriever import Retriever
    from llm_engine import LLMEngine


# These words indicate that the query refers to a previous topic
# (pronoun / follow-up reference). If they appear, we include the previous user query
# in the retrieval context as well.
REFERENCE_WORDS = {"it", "its", "that", "this", "one", "those", "these"}


class RAGPipeline:
    def __init__(self):
        print("Initializing RAG Pipeline...")
        self.retriever = Retriever()
        self.retriever.load_index()   # Load the prebuilt FAISS index
        self.llm = LLMEngine()
        print("RAG Pipeline ready.\n")

    def _build_search_query(self, user_query: str, history: list) -> str:
        """
        If the current query contains reference words (it/that/etc.) and history exists,
        we combine the previous user query as well to help retrieval understand what "it" refers to.
        """
        words = set(user_query.lower().replace("?", "").split())
        if history and words & REFERENCE_WORDS:
            last_user_query = history[-1]["user"]
            return f"{last_user_query}. {user_query}"
        return user_query

    def answer(self, user_query: str, history: list = None) -> dict:
        """
        Full RAG flow: contextual retrieve -> generate.
        history: list of {"user": ..., "assistant": ...} dicts (previous conversation)
        Returns a dict with the answer and debug info.
        """
        if history is None:
            history = []

        search_query = self._build_search_query(user_query, history)

        # Step 1: Retrieval (contextual query se)
        retrieved = self.retriever.search_with_threshold(search_query)
        context_texts = [r["text"] for r in retrieved]

        # Step 2: Generation (pass the original user_query to the LLM so the answer stays natural)
        answer_text = self.llm.generate_answer(user_query, context_texts)

        return {
            "query": user_query,
            "search_query": search_query,
            "answer": answer_text,
            "retrieved_chunks": retrieved,
            "num_matches": len(retrieved)
        }


if __name__ == "__main__":
    pipeline = RAGPipeline()

    # Test: with a follow-up query
    print("=" * 60)
    r1 = pipeline.answer("What is the price of smart watch pro?")
    print(f"Q: {r1['query']}\nA: {r1['answer']}\n")

    history = [{"user": r1["query"], "assistant": r1["answer"]}]

    print("=" * 60)
    r2 = pipeline.answer("What is its warranty?", history=history)
    print(f"Q: {r2['query']}")
    print(f"(Search query used: {r2['search_query']})")
    print(f"A: {r2['answer']}\n")