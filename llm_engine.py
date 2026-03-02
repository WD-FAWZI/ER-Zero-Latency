"""
llm_engine.py — Medical LLM Reasoning Engine (Event-Driven, Non-Blocking)

This module provides a background AI reasoning engine that analyzes clinical
events detected by the VisionEngine. It runs entirely in a daemon thread
so the main cv2.imshow video loop is NEVER blocked.

Architecture:
    Main Thread (video loop) → enqueue event → Queue → Worker Thread → LLM call → latest_insight

Thread Safety:
    - queue.Queue is inherently thread-safe for producer/consumer patterns.
    - self.latest_insight is protected by a threading.Lock for atomic reads/writes.
"""

import time
import queue
import threading
import requests


class MedicalLLMEngine:
    """
    Asynchronous Medical LLM engine that processes clinical events in a
    background thread and exposes the latest insight via a thread-safe getter.
    
    Usage:
        engine = MedicalLLMEngine()
        engine.analyze_event("Ahmed_Ali", "Cardiac Event Detected", {...})
        ...
        insight = engine.get_latest_insight()  # Non-blocking, returns immediately
        ...
        engine.shutdown()  # Graceful cleanup
    """

    # Sentinel object used to signal the worker thread to shut down gracefully
    _SHUTDOWN_SENTINEL = object()

    def __init__(self):
        """
        Initialize the LLM engine:
          1. Create a thread-safe job queue.
          2. Create a lock to protect the shared `latest_insight` variable.
          3. Spin up a daemon worker thread that consumes jobs from the queue.
        """
        # --- LLM Gateway Configuration ---
        self.api_url = "https://api.mistral.ai/v1/chat/completions"
        self.token = "KEst5NqNORpi4csgL8ZKfoUMUPKabwqd"
        self.model_name = "mistral-small-latest"

        # Thread-safe FIFO queue for incoming analysis jobs
        self._job_queue = queue.Queue()

        # Lock to protect reads/writes to self._latest_insight
        self._insight_lock = threading.Lock()
        self._latest_insight = ""

        # Status flag to indicate when the engine is actively processing
        self._is_processing = False
        self._processing_lock = threading.Lock()

        # Create and start the daemon worker thread
        # Daemon=True ensures the thread dies automatically if the main program exits
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="MedicalLLM-Worker",
            daemon=True
        )
        self._worker_thread.start()
        print("[MedicalLLMEngine] Initialized — Background worker thread started.")

    # ------------------------------------------------------------------
    # PUBLIC API (called from the main thread — all non-blocking)
    # ------------------------------------------------------------------

    def analyze_event(self, patient_name: str, event_description: str, vitals: dict):
        """
        Enqueue a clinical event for background LLM analysis.

        This method returns IMMEDIATELY — it simply drops the job into the
        queue and the worker thread picks it up asynchronously.

        Args:
            patient_name (str): Name of the identified patient (e.g., "Ahmed_Ali").
            event_description (str): Description of the detected event
                                     (e.g., "CRITICAL: Potential Cardiac Event").
            vitals (dict):  Dictionary of current vital signs / telemetry data.
        """
        job = {
            "patient_name": patient_name,
            "event_description": event_description,
            "vitals": vitals,
            "timestamp": time.strftime("%H:%M:%S")
        }
        self._job_queue.put(job)
        print(f"[MedicalLLMEngine] Event queued for analysis: {event_description}")

    def get_latest_insight(self) -> str:
        """
        Thread-safe getter for the most recent LLM insight.

        Returns immediately with whatever insight is currently available
        (empty string if no analysis has completed yet).

        Returns:
            str: The latest medical insight string, or "" if none available.
        """
        with self._insight_lock:
            return self._latest_insight

    def is_processing(self) -> bool:
        """
        Check if the engine is currently processing a job.

        Returns:
            bool: True if the worker is actively running an LLM analysis.
        """
        with self._processing_lock:
            return self._is_processing

    def shutdown(self):
        """
        Gracefully shut down the worker thread by sending a sentinel value
        into the queue. Blocks until the worker finishes its current job.
        """
        print("[MedicalLLMEngine] Shutdown requested — draining queue...")
        self._job_queue.put(self._SHUTDOWN_SENTINEL)
        self._worker_thread.join(timeout=10)
        print("[MedicalLLMEngine] Worker thread stopped. Shutdown complete.")

    # ------------------------------------------------------------------
    # PRIVATE INTERNALS (run exclusively on the worker thread)
    # ------------------------------------------------------------------

    def _worker_loop(self):
        """
        Main loop for the background worker thread.
        Blocks on queue.get() waiting for jobs, processes them one at a time,
        and writes the result to self._latest_insight.
        """
        while True:
            # Block until a job is available (this does NOT block the main thread)
            job = self._job_queue.get()

            # Check for shutdown sentinel
            if job is self._SHUTDOWN_SENTINEL:
                self._job_queue.task_done()
                break

            # Mark as processing
            with self._processing_lock:
                self._is_processing = True

            try:
                # Run the real LLM API call
                insight = self._call_llm_api(job)

                # Thread-safe write of the result
                with self._insight_lock:
                    self._latest_insight = insight

                print(f"[MedicalLLMEngine] Analysis complete: {insight[:80]}...")

            except Exception as e:
                # Never let worker thread crash — log and continue
                print(f"[MedicalLLMEngine] ERROR during analysis: {e}")
                with self._insight_lock:
                    self._latest_insight = f"LLM Error: {e}"

            finally:
                # Mark as no longer processing
                with self._processing_lock:
                    self._is_processing = False
                self._job_queue.task_done()

    def _call_llm_api(self, job_data: dict) -> str:
        """
        Call the Hackathon Gateway LLM API (OpenAI/Mistral-compatible
        chat completions endpoint) and return the assistant's response.

        This runs on the WORKER thread, so the main video loop is never
        blocked regardless of network latency.

        Args:
            job_data (dict): Contains patient_name, event_description,
                             vitals, and timestamp.

        Returns:
            str: The LLM-generated medical insight, or a fallback error
                 string if the network call fails.
        """
        patient_name = job_data.get("patient_name", "Unknown")
        event_description = job_data.get("event_description", "N/A")
        vitals = job_data.get("vitals", {})
        timestamp = job_data.get("timestamp", "--:--:--")

        display_name = patient_name.replace("_", " ") if patient_name else "Unknown"

        # Format vitals for the prompt
        hr = vitals.get("heart_rate", "N/A")
        spo2 = vitals.get("spo2", "N/A")
        bp = vitals.get("blood_pressure", "N/A")

        system_prompt = (
            "You are an AI Medical Triage Assistant analyzing live CCTV ER feeds. "
            "You will receive the patient's name, vitals, and a visual event description. "
            "Provide a highly concise, punchy medical insight (max 2 sentences) suitable "
            "for a HUD display. Focus strictly on immediate life-threatening correlations."
        )

        user_prompt = (
            f"Patient: {display_name}\n"
            f"Vitals — HR: {hr} bpm | SpO2: {spo2}% | BP: {bp} mmHg\n"
            f"Visual Event [{timestamp}]: {event_description}"
        )

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        try:
            response = requests.post(
                self.api_url,
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=10,
            )

            # --- Verbose debug logging for non-200 responses ---
            if response.status_code != 200:
                print(f"[DEBUG MISTRAL API] Status: {response.status_code}, Body: {response.text}")
                return f"[API ERROR] Gateway returned status {response.status_code}."

            content = response.json()["choices"][0]["message"]["content"]
            return f"[{timestamp}] {content.strip()}"

        except requests.exceptions.RequestException as e:
            print(f"[MedicalLLMEngine] Network/request error: {e}")
            return "[NETWORK ERROR] LLM Gateway unreachable."

        except (KeyError, IndexError, ValueError) as e:
            print(f"[MedicalLLMEngine] Response parsing error: {e}")
            print(f"[DEBUG MISTRAL API] Raw response: {response.text}")
            return "[PARSE ERROR] Unexpected response format from gateway."
