"""
Orchestrator Module -- LangGraph based state machine.

Kaam: Ek "conversation turn" (Listen -> Transcribe -> Retrieve -> Generate ->
Speak) ko ek clean, structured graph ki tarah define karna. Har node ka
apna specific kaam hai, aur graph khud decide karta hai kis node ke baad
kaunsa node chalega (conditional edges).

Ye design isliye acha hai kyunke:
- Future mein koi ek step change karni ho (jaise "Retrieve" ke baad ek
  "Verify" step add karni ho) to sirf ek node add karna hai, baaki
  system nahi todna
- Flow bilkul saaf dikhta hai -- debug karna aasan hai
"""

from typing import TypedDict, List, Dict, Optional
from langgraph.graph import StateGraph, END

try:
    from src.vad import VoiceRecorder
    from src.stt import STTEngine
    from src.rag_pipeline import RAGPipeline
    from src.tts import TTSEngine
except ImportError:
    from vad import VoiceRecorder
    from stt import STTEngine
    from rag_pipeline import RAGPipeline
    from tts import TTSEngine


EXIT_PHRASES = {"exit", "quit", "stop", "bye", "goodbye"}
MAX_HISTORY_TURNS = 3   # sirf last 3 exchanges yaad rakhte hain (zyada context = zyada RAM/slow)


class ConversationState(TypedDict):
    user_text: str
    answer: str
    history: List[Dict[str, str]]
    should_exit: bool
    num_matches: int


class VoiceAgentOrchestrator:
    def __init__(self):
        print("Loading all components...")
        self.recorder = VoiceRecorder()
        self.stt = STTEngine()
        self.pipeline = RAGPipeline()
        self.tts = TTSEngine()
        print("All components loaded.\n")

        self.session_history: List[Dict[str, str]] = []   # voice aur text dono isi ko share karte hain
        self.graph = self._build_graph()

    # ---------------- NODES ----------------

    def _node_listen(self, state: ConversationState) -> ConversationState:
        """Mic se sunta hai aur text mein convert karta hai."""
        stop_check = getattr(self, "_current_stop_check", None)
        audio = self.recorder.record_until_silence(stop_check=stop_check)
        if len(audio) == 0:
            state["user_text"] = ""
            return state

        text = self.stt.transcribe(audio)
        state["user_text"] = text.strip()
        return state

    def _node_check_exit(self, state: ConversationState) -> ConversationState:
        """Check karta hai ke user ne exit bola ya nahi."""
        cleaned = state["user_text"].lower().rstrip(".!?")
        state["should_exit"] = cleaned in EXIT_PHRASES
        return state

    def _node_retrieve_generate(self, state: ConversationState) -> ConversationState:
        """RAG pipeline se jawab nikaalta hai, history ko context ki tarah use karta hai."""
        result = self.pipeline.answer(state["user_text"], history=state["history"])
        state["answer"] = result["answer"]
        state["num_matches"] = result["num_matches"]
        return state

    def _node_speak(self, state: ConversationState) -> ConversationState:
        """Jawab bolta hai aur history update karta hai."""
        print(f"Agent: {state['answer']}")
        self.tts.speak(state["answer"])

        # History update -- sirf last N turns rakhte hain
        state["history"].append({"user": state["user_text"], "assistant": state["answer"]})
        state["history"] = state["history"][-MAX_HISTORY_TURNS:]
        return state

    def _node_speak_goodbye(self, state: ConversationState) -> ConversationState:
        print("Agent: Allah Hafiz!")
        self.tts.speak("Allah Hafiz!")
        return state

    # ---------------- ROUTING (conditional edges) ----------------

    def _route_after_listen(self, state: ConversationState) -> str:
        if not state["user_text"]:
            return "empty"   # kuch bola hi nahi -- dobara suno
        return "check_exit"

    def _route_after_exit_check(self, state: ConversationState) -> str:
        if state["should_exit"]:
            return "exit"
        return "continue"

    # ---------------- GRAPH BUILD ----------------

    def _build_graph(self):
        graph = StateGraph(ConversationState)

        graph.add_node("listen", self._node_listen)
        graph.add_node("check_exit", self._node_check_exit)
        graph.add_node("retrieve_generate", self._node_retrieve_generate)
        graph.add_node("speak", self._node_speak)
        graph.add_node("speak_goodbye", self._node_speak_goodbye)

        graph.set_entry_point("listen")

        graph.add_conditional_edges(
            "listen",
            self._route_after_listen,
            {"empty": END, "check_exit": "check_exit"}
        )

        graph.add_conditional_edges(
            "check_exit",
            self._route_after_exit_check,
            {"exit": "speak_goodbye", "continue": "retrieve_generate"}
        )

        graph.add_edge("retrieve_generate", "speak")
        graph.add_edge("speak", END)
        graph.add_edge("speak_goodbye", END)

        return graph.compile()

    # ---------------- PUBLIC: SINGLE TURN (UI ke liye) ----------------

    def run_turn(self, stop_check=None) -> ConversationState:
        """
        Ek poora "turn" chalata hai (listen -> ... -> speak) aur result state
        return karta hai. History ab internally (self.session_history) mein
        automatically maintain hoti hai -- caller ko khud track nahi karni
        padti, aur voice + typed queries dono isi shared history ko use
        karte hain.

        stop_check: optional callable -- True return kare to "listening" phase
        turant cancel ho jati hai (warna Stop button 15 second tak block ho sakta tha).
        """
        self._current_stop_check = stop_check
        state: ConversationState = {
            "user_text": "",
            "answer": "",
            "history": self.session_history,
            "should_exit": False,
            "num_matches": 0
        }
        result = self.graph.invoke(state)
        self.session_history = result["history"]
        return result

    def answer_text(self, text: str, speak: bool = True) -> dict:
        """
        Typed (non-voice) query ke liye -- UI ke text input box se aata hai.
        Wahi shared session_history use karti hai jo voice conversation use
        karti hai, taake context (follow-up questions) dono jagah se kaam kare.
        """
        result = self.pipeline.answer(text, history=self.session_history)

        if speak:
            self.tts.speak(result["answer"])

        self.session_history.append({"user": text, "assistant": result["answer"]})
        self.session_history = self.session_history[-MAX_HISTORY_TURNS:]

        return result

    # ---------------- PUBLIC RUN LOOP (CLI ke liye) ----------------

    def run(self):
        """
        CLI mode -- terminal se chalane ke liye. Internally run_turn() hi
        use karta hai, bas khud loop karta hai.
        """
        print("=" * 50)
        print("Voice Agent Ready! Bolna shuru karein.")
        print("(Band karne ke liye 'exit' ya 'quit' bolein, ya Ctrl+C dabayein)")
        print("=" * 50 + "\n")

        try:
            while True:
                result_state = self.run_turn()

                if not result_state["user_text"]:
                    continue   # kuch bola nahi -- dobara suno

                print(f"User: {result_state['user_text']}")

                if result_state["should_exit"]:
                    break

                print(f"(Debug: {result_state['num_matches']} matches mile)\n")

        except KeyboardInterrupt:
            print("\n\nVoice Agent band ho gaya (Ctrl+C se).")
        finally:
            self.recorder.close()


if __name__ == "__main__":
    orchestrator = VoiceAgentOrchestrator()
    orchestrator.run()