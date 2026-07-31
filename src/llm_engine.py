"""
LLM Engine Module.

Purpose: Load and run a local quantized LLM (Qwen2.5-3B-Instruct GGUF) through llama.cpp.
This is the main "brain" of the system that reads the retrieved context and writes a human-like answer.
"""

from llama_cpp import Llama

try:
    from src.config import LLM_MODEL_PATH, LLM_CONTEXT_SIZE, LLM_THREADS, LLM_MAX_TOKENS
except ImportError:
    from config import LLM_MODEL_PATH, LLM_CONTEXT_SIZE, LLM_THREADS, LLM_MAX_TOKENS


# Strict system prompt — this is the most important part for preventing hallucinations.
SYSTEM_PROMPT = """You are a helpful voice assistant for a product catalog store.

STRICT RULES (follow these exactly, no exceptions):
1. ONLY use the information given to you in the "Context" section below to answer.
2. NEVER use your own general knowledge to answer product questions.
3. If the Context does not contain the answer, respond EXACTLY with:
   "I do not have that information available."
4. Do not guess, assume, or make up any price, stock status, or product detail.
5. Only answer what was specifically asked. If the Context contains multiple products but the
   question is about one specific product, mention ONLY that product — do not add extra
   unrelated details about other products in the Context.
6. Keep answers short, natural, and conversational (2-3 sentences max) — this will be spoken aloud.
7. ALWAYS reply in English only. Never use Urdu script or any other script/language, even if asked.
"""


class LLMEngine:
    def __init__(self, model_path: str = LLM_MODEL_PATH):
        print(f"Loading LLM from: {model_path}")
        self.llm = Llama(
            model_path=model_path,
            n_ctx=LLM_CONTEXT_SIZE,
            n_threads=LLM_THREADS,
            n_batch=256,
            verbose=False,
        )
        print("LLM loaded successfully.")

    def generate_answer(self, user_query: str, context_chunks: list[str]) -> str:
        """
        user_query: the question asked by the user
        context_chunks: relevant text chunks returned by the retriever (list of strings)

        If context_chunks is empty (retrieval found nothing), we do not call the LLM and
        directly return a fallback message. This also reduces latency and eliminates hallucination risk.
        """
        if not context_chunks:
            return "I do not have that information available."

        context_text = "\n".join(f"- {c}" for c in context_chunks)

        user_message = f"""Context:
{context_text}

Question: {user_query}

Answer using ONLY the context above:"""

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ]

        response = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=LLM_MAX_TOKENS,
            temperature=0.2,
            top_p=0.9,
        )

        answer = response["choices"][0]["message"]["content"].strip()
        return answer


if __name__ == "__main__":
    engine = LLMEngine()

    # Test 1: With context (normal case)
    test_context = [
        "Product ID: P006. Product Name: Smart Watch Fitness Band. Category: Wearables. Price (PKR): 4200. Stock Status: In Stock. Warranty: 1 Year"
    ]
    print("\nTest 1 (with context):")
    print(engine.generate_answer("What is the price of the smart watch?", test_context))

    # Test 2: Empty context (the LLM should not guess)
    print("\nTest 2 (no context - should refuse gracefully):")
    print(engine.generate_answer("Do you have an iPhone 15?", []))