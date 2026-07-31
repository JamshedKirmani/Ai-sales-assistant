"""
Desktop UI module for PyQt5.

Purpose: A clean, simple desktop interface for the full voice agent.

Design decisions:
1. The voice loop runs in a QThread, so the UI never freezes even while the
   agent is listening or thinking.
2. Model loading also happens in a background thread (the first time you press
   Start), so the UI remains responsive immediately.
3. Excel updates do not require loading the full orchestrator (LLM + STT + TTS);
   only a lightweight Retriever object is needed, so this feature stays fast and
   works even when the agent is not running.
"""

import sys
import os
import shutil

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QTextEdit, QLineEdit, QLabel, QFileDialog, QMessageBox
)
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QFont

try:
    from src.orchestrator import VoiceAgentOrchestrator
    from src.retriever import Retriever
    from src.config import RAW_EXCEL_DIR
except ImportError:
    from orchestrator import VoiceAgentOrchestrator
    from retriever import Retriever
    from config import RAW_EXCEL_DIR


class VoiceAgentWorker(QThread):
    """Background thread that runs the full voice loop without freezing the UI."""

    turn_completed = pyqtSignal(str, str, int)   # user_text, answer, num_matches
    status_changed = pyqtSignal(str)
    exited = pyqtSignal()
    ready = pyqtSignal()

    def __init__(self, orchestrator_holder: dict):
        super().__init__()
        self.orchestrator_holder = orchestrator_holder   # dict used to reuse the orchestrator between restarts
        self._running = True

    def run(self):
        # Models are loaded once here and then reused on later Start/Stop actions.
        if self.orchestrator_holder.get("instance") is None:
            self.status_changed.emit("Loading models (this may take a bit the first time)...")
            self.orchestrator_holder["instance"] = VoiceAgentOrchestrator()

        orchestrator = self.orchestrator_holder["instance"]
        self.ready.emit()
        self.status_changed.emit("Listening...")

        while self._running:
            result = orchestrator.run_turn(stop_check=lambda: not self._running)

            if not self._running:
                break

            if not result["user_text"]:
                continue   # no speech detected; listen again

            if result["should_exit"]:
                self.turn_completed.emit(result["user_text"], "Goodbye!", 0)
                self.exited.emit()
                break

            self.turn_completed.emit(result["user_text"], result["answer"], result["num_matches"])

    def stop(self):
        self._running = False


class TextQueryWorker(QThread):
    """Lightweight background thread for typed queries so TTS/LLM calls do not freeze the UI."""

    result_ready = pyqtSignal(str, str, int)

    def __init__(self, orchestrator_holder: dict, text: str):
        super().__init__()
        self.orchestrator_holder = orchestrator_holder
        self.text = text

    def run(self):
        if self.orchestrator_holder.get("instance") is None:
            self.orchestrator_holder["instance"] = VoiceAgentOrchestrator()

        orchestrator = self.orchestrator_holder["instance"]
        result = orchestrator.answer_text(self.text)
        self.result_ready.emit(self.text, result["answer"], result["num_matches"])


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Offline Voice Product Assistant")
        self.resize(650, 700)

        # Keep the orchestrator in a dictionary so it can be reused between worker restarts
        # without reloading the models each time.
        self.orchestrator_holder = {"instance": None}
        self.worker = None

        self._build_ui()

    # ---------------- UI BUILD ----------------

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setSpacing(12)
        layout.setContentsMargins(20, 20, 20, 20)

        title = QLabel("Offline Voice Product Assistant")
        title.setFont(QFont("Segoe UI", 16, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        self.status_label = QLabel("Status: Not started")
        self.status_label.setFont(QFont("Segoe UI", 10))
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("color: #555; padding: 4px;")
        layout.addWidget(self.status_label)

        self.chat_log = QTextEdit()
        self.chat_log.setReadOnly(True)
        self.chat_log.setFont(QFont("Segoe UI", 10))
        self.chat_log.setStyleSheet(
            "background-color: #fafafa; border: 1px solid #ddd; "
            "border-radius: 8px; padding: 10px;"
        )
        layout.addWidget(self.chat_log)

        # --- Text input row (typed queries as a fallback to voice) ---
        text_input_layout = QHBoxLayout()
        text_input_layout.setSpacing(8)

        self.text_input = QLineEdit()
        self.text_input.setPlaceholderText("Type a question here...")
        self.text_input.setFont(QFont("Segoe UI", 10))
        self.text_input.setMinimumHeight(36)
        self.text_input.setStyleSheet(
            "QLineEdit { border: 1px solid #ccc; border-radius: 6px; padding: 6px; }"
        )
        self.text_input.returnPressed.connect(self._send_text_query)
        text_input_layout.addWidget(self.text_input)

        self.send_btn = QPushButton("Send")
        self.send_btn.setFont(QFont("Segoe UI", 10, QFont.Bold))
        self.send_btn.setMinimumHeight(36)
        self.send_btn.setStyleSheet(
            "QPushButton { background-color: #555; color: white; border-radius: 6px; padding: 0 16px; }"
            "QPushButton:hover { background-color: #333; }"
        )
        self.send_btn.clicked.connect(self._send_text_query)
        text_input_layout.addWidget(self.send_btn)

        layout.addLayout(text_input_layout)

        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(10)

        self.start_stop_btn = QPushButton("Start Listening")
        self.start_stop_btn.setFont(QFont("Segoe UI", 11, QFont.Bold))
        self.start_stop_btn.setMinimumHeight(42)
        self.start_stop_btn.setStyleSheet(
            "QPushButton { background-color: #2f5496; color: white; border-radius: 8px; }"
            "QPushButton:hover { background-color: #24406e; }"
            "QPushButton:disabled { background-color: #9aa5b1; }"
        )
        self.start_stop_btn.clicked.connect(self._toggle_agent)
        btn_layout.addWidget(self.start_stop_btn)

        self.upload_btn = QPushButton("Update Knowledge Base (Excel)")
        self.upload_btn.setFont(QFont("Segoe UI", 11, QFont.Bold))
        self.upload_btn.setMinimumHeight(42)
        self.upload_btn.setStyleSheet(
            "QPushButton { background-color: #4c8c4a; color: white; border-radius: 8px; }"
            "QPushButton:hover { background-color: #3b6e3a; }"
        )
        self.upload_btn.clicked.connect(self._upload_excel)
        btn_layout.addWidget(self.upload_btn)

        layout.addLayout(btn_layout)

    def _append_chat(self, speaker: str, text: str, color: str):
        self.chat_log.append(f'<p style="margin:6px 0;"><b style="color:{color};">{speaker}:</b> {text}</p>')

    # ---------------- START / STOP ----------------

    def _toggle_agent(self):
        if self.worker is None or not self.worker.isRunning():
            self._start_agent()
        else:
            self._stop_agent()

    def _start_agent(self):
        self.start_stop_btn.setEnabled(False)
        self.status_label.setText("Status: Starting...")

        self.worker = VoiceAgentWorker(self.orchestrator_holder)
        self.worker.turn_completed.connect(self._on_turn_completed)
        self.worker.status_changed.connect(self._on_status_changed)
        self.worker.exited.connect(self._on_agent_exited)
        self.worker.ready.connect(self._on_worker_ready)
        self.worker.start()

    def _on_worker_ready(self):
        self.start_stop_btn.setText("Stop Listening")
        self.start_stop_btn.setEnabled(True)

    def _stop_agent(self):
        if self.worker:
            self.worker.stop()
            self.worker.wait(3000)   # stop immediately as soon as the stop check is triggered
        self.start_stop_btn.setText("Start Listening")
        self.status_label.setText("Status: Stopped")

    def _on_status_changed(self, status: str):
        self.status_label.setText(f"Status: {status}")

    def _on_turn_completed(self, user_text: str, answer: str, num_matches: int):
        self._append_chat("You", user_text, "#2f5496")
        self._append_chat("Agent", answer, "#4c8c4a")
        self.status_label.setText("Status: Listening...")

    def _on_agent_exited(self):
        self.start_stop_btn.setText("Start Listening")
        self.status_label.setText("Status: Stopped (agent said goodbye)")

    # ---------------- TEXT QUERY (typed input) ----------------

    def _send_text_query(self):
        text = self.text_input.text().strip()
        if not text:
            return

        if self.worker and self.worker.isRunning():
            QMessageBox.information(
                self, "Agent Listening",
                "The voice agent is currently listening through the microphone. To send a text query, "
                "first press 'Stop Listening' or simply speak to the agent."
            )
            return

        self.text_input.clear()
        self.send_btn.setEnabled(False)
        self.status_label.setText("Status: Thinking...")

        self.text_worker = TextQueryWorker(self.orchestrator_holder, text)
        self.text_worker.result_ready.connect(self._on_text_result)
        self.text_worker.start()

    def _on_text_result(self, user_text: str, answer: str, num_matches: int):
        self._append_chat("You", user_text, "#2f5496")
        self._append_chat("Agent", answer, "#4c8c4a")
        self.send_btn.setEnabled(True)
        self.status_label.setText("Status: Ready")

    # ---------------- EXCEL UPLOAD (Knowledge Base Refresh) ----------------

    def _upload_excel(self):
        if self.worker and self.worker.isRunning():
            QMessageBox.warning(
                self, "Agent Running",
                "Stop the agent with 'Stop Listening' before updating the Excel file."
            )
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Excel File", "", "Excel Files (*.xlsx *.xls)"
        )
        if not file_path:
            return

        try:
            os.makedirs(RAW_EXCEL_DIR, exist_ok=True)

            abs_source_path = os.path.abspath(file_path)
            dest_path = os.path.join(RAW_EXCEL_DIR, os.path.basename(file_path))
            abs_dest_path = os.path.abspath(dest_path)

            if abs_source_path != abs_dest_path:
                # Remove older Excel files, unless the selected file is already the same file.
                # Otherwise, deleting the file and then copying it back would fail.
                for f in os.listdir(RAW_EXCEL_DIR):
                    existing_path = os.path.join(RAW_EXCEL_DIR, f)
                    if os.path.abspath(existing_path) != abs_source_path:
                        os.remove(existing_path)
                shutil.copy(file_path, dest_path)
            # else: the user selected a file that is already in the knowledge base,
            # so no copy is necessary; we can rebuild directly.

            self.status_label.setText("Status: Rebuilding knowledge base...")
            QApplication.processEvents()

            # If the orchestrator is already loaded, reuse its retriever instead of loading
            # the embedding model again. Otherwise, create a lightweight standalone Retriever.
            if self.orchestrator_holder.get("instance") is not None:
                retriever = self.orchestrator_holder["instance"].pipeline.retriever
            else:
                retriever = Retriever()

            retriever.build_index(dest_path)

            self.status_label.setText("Status: Knowledge base updated!")
            QMessageBox.information(self, "Success", "Knowledge base successfully updated!")
        except Exception as e:
            self.status_label.setText("Status: Update failed")
            QMessageBox.critical(self, "Error", f"Update failed: {e}")

    # ---------------- CLEANUP ----------------

    def closeEvent(self, event):
        if self.worker:
            self.worker.stop()
            self.worker.wait(2000)
        if self.orchestrator_holder.get("instance") is not None:
            self.orchestrator_holder["instance"].recorder.close()
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()