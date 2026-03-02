"""
main.py — ER Zero Latency: Smart Triage Copilot (Performance-Optimized Demo)

Architecture designed for buttery-smooth 30fps playback:
    - FaceEngine runs in a BACKGROUND THREAD (never blocks main loop)
    - MediaPipe inference runs on DOWNSCALED 640x360 frames (4x faster)
    - Dynamic frame sync pads remaining time to ~33ms per frame
    - No time.sleep() anywhere — all timing via cv2.waitKey()

Video source: demo_video.mp4 (auto-loops for continuous demo)
"""

import cv2
import time
import numpy as np
from vision_engine import VisionEngine
from ui_manager import UIManager
from face_engine import FaceEngine
from llm_engine import MedicalLLMEngine
from patient_data import get_patient_data


# =====================================================================
# PERFORMANCE CONSTANTS
# =====================================================================
TARGET_FPS = 30
FRAME_TIME_MS = 1000.0 / TARGET_FPS           # ~33.3ms per frame
INFERENCE_WIDTH = 640                           # Downscaled inference resolution
INFERENCE_HEIGHT = 360
FACE_SUBMIT_INTERVAL = 30                       # Submit face frame every N frames
ID_FREEZE_DURATION = 5.0                        # Seconds to hold the ID confirmation overlay
DIAGNOSTIC_FREEZE_DURATION = 7.0                # Seconds to hold the LLM diagnostic overlay


def main():
    print("=" * 55)
    print("  ER ZERO LATENCY — Smart Triage Copilot v3.0")
    print("  Mode: Video Demo | Target: 30 FPS")
    print("=" * 55)

    # =========================================================
    # VIDEO SOURCE
    # =========================================================
    VIDEO_SOURCE = "demo_video.mp4"
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print(f"ERROR: Could not open '{VIDEO_SOURCE}'")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[Main] Video: {width}x{height} | Inference: {INFERENCE_WIDTH}x{INFERENCE_HEIGHT}")

    # =========================================================
    # INITIALIZE ENGINES
    # =========================================================
    vision_engine = VisionEngine()
    ui_manager = UIManager(width, height)
    face_engine = FaceEngine(db_path="patients_db")       # Threaded — never blocks
    llm_engine = MedicalLLMEngine()                        # Threaded — never blocks

    print("[Main] All engines initialized. Press 'q' to quit.\n")

    # =========================================================
    # STATE
    # =========================================================
    prev_time = time.time()
    latency_rolling_avg = 15  # Initial estimate (ms)

    frame_count = 0
    current_patient_name = "Scanning..."
    current_patient_data = get_patient_data("Scanning...")

    last_llm_trigger_time = 0.0
    LLM_COOLDOWN_SECONDS = 10

    # --- Cinematic ID Freeze: fires ONCE when patient is first identified ---
    has_performed_id_freeze = False

    # --- Diagnostic Freeze: fires ONCE at end-of-video if a critical event occurred ---
    is_critical_triggered = False
    last_frame = None

    # =========================================================
    # FORCE FULLSCREEN MODE (For Clean Demo Recording)
    # =========================================================
    cv2.namedWindow("ER ZERO LATENCY - Smart Triage Copilot", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("ER ZERO LATENCY - Smart Triage Copilot", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # =========================================================
    # MAIN VIDEO LOOP — UI fluidity is the top priority
    # =========================================================
    while True:
        frame_start = time.time()

        ret, frame = cap.read()

        # --- End of video: Diagnostic Freeze or exit ---
        if not ret:
            # If a critical event was detected, freeze on the last frame
            # and wait for the LLM insight before exiting.
            if is_critical_triggered and last_frame is not None:
                _show_diagnostic_freeze_overlay(
                    last_frame, width, height, llm_engine
                )
            break

        # 1. Mirror flip
        frame = cv2.flip(frame, 1)

        # -------------------------------------------------------
        # 2. FACE RECOGNITION — fully decoupled via background thread
        # -------------------------------------------------------
        if frame_count % FACE_SUBMIT_INTERVAL == 0:
            face_engine.submit_frame(frame.copy())  # Non-blocking enqueue

        # Always read the latest patient ID (instant, thread-safe)
        latest_id = face_engine.get_patient_id()
        # QA FIX: Only trigger logic if it's a real name (not Scanning, not Unknown)
        if latest_id != current_patient_name and latest_id not in ["Scanning...", "Unknown"]:
            current_patient_name = latest_id
            current_patient_data = get_patient_data(current_patient_name)

            # =============================================================
            # CINEMATIC ID FREEZE — masks the video cut with a 3s overlay
            # QA FIX: ONLY triggers for "Julian_M_Sterling", never "Unknown".
            # =============================================================
            if current_patient_name == "Julian_M_Sterling" and not has_performed_id_freeze:
                has_performed_id_freeze = True
                _show_id_freeze_overlay(frame, width, height, current_patient_data, cap)
                prev_time = time.time()  # Reset timing after freeze

        frame_count += 1

        # -------------------------------------------------------
        # 3. VISION ENGINE — downscaled inference for 4x speedup
        # -------------------------------------------------------
        small_frame = cv2.resize(frame, (INFERENCE_WIDTH, INFERENCE_HEIGHT))
        processed_frame, is_critical = vision_engine.process_frame(
            small_frame, original_frame=frame
        )

        # -------------------------------------------------------
        # 4. LLM TRIGGER (debounced, non-blocking)
        # -------------------------------------------------------
        now = time.time()
        if is_critical and (now - last_llm_trigger_time) > LLM_COOLDOWN_SECONDS:
            is_critical_triggered = True
            last_llm_trigger_time = now
            llm_engine.analyze_event(
                patient_name=current_patient_name,
                event_description="CRITICAL: Potential Cardiac Event — Hands on chest + forward lean",
                vitals={
                    'heart_rate': current_patient_data.get('heart_rate', 0),
                    'spo2': current_patient_data.get('spo2', 0),
                    'blood_pressure': current_patient_data.get('blood_pressure', '--/--'),
                }
            )

        # -------------------------------------------------------
        # 5. TELEMETRY
        # -------------------------------------------------------
        fps = int(1.0 / (now - prev_time)) if (now - prev_time) > 0 else 0
        prev_time = now

        latency_ms = int((now - frame_start) * 1000)
        latency_rolling_avg = int(0.9 * latency_rolling_avg + 0.1 * latency_ms)

        telemetry = {
            'resolution':   f"{width}x{height}",
            'latency':      max(1, latency_rolling_avg),
            'fps':          max(1, fps),
            'patient_name': current_patient_name,
            'patient_data': current_patient_data,
            'llm_insight':  llm_engine.get_latest_insight(),
        }

        # -------------------------------------------------------
        # 6. HUD OVERLAY
        # -------------------------------------------------------
        final_frame = ui_manager.draw_hud(processed_frame, telemetry, is_critical)

        # -------------------------------------------------------
        # 7. DISPLAY + DYNAMIC FRAME SYNC
        # -------------------------------------------------------
        cv2.imshow("ER ZERO LATENCY - Smart Triage Copilot", final_frame)

        # Keep a reference to the last good frame for diagnostic freeze
        last_frame = final_frame.copy()

        elapsed_ms = (time.time() - frame_start) * 1000.0
        wait_ms = max(1, int(FRAME_TIME_MS - elapsed_ms))

        if cv2.waitKey(wait_ms) & 0xFF == ord('q'):
            break

    # =========================================================
    # CLEANUP
    # =========================================================
    face_engine.shutdown()
    llm_engine.shutdown()
    cap.release()
    cv2.destroyAllWindows()
    vision_engine.release()
    print("\n[Main] System Shutdown Complete.")


# =================================================================
# CINEMATIC HELPER — ID Confirmation Freeze Overlay
# =================================================================

def _show_id_freeze_overlay(frame, width, height, patient_data, cap):
    """
    Display a 5-second cinematic "PATIENT ID CONFIRMED" overlay with
    cyberpunk targeting brackets around the face and EHR data.
    Pauses video playback to mask the raw cut in the demo footage.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    green_accent = (0, 220, 80)        # BGR — medical neon green
    white = (230, 230, 230)
    cyan = (230, 200, 0)               # BGR — teal/cyan accent

    patient_name = patient_data.get('full_name', 'Unknown')
    history = patient_data.get('history', 'N/A')
    blood_type = patient_data.get('blood_type', '--')

    # Create the frozen display frame
    frozen = frame.copy()

    # =================================================================
    # CYBERPUNK TARGETING BRACKETS around center-of-frame (face region)
    # =================================================================
    cx, cy = width // 2, height // 2
    box_w, box_h = 200, 240
    bx1, by1 = cx - box_w // 2, cy - box_h // 2
    bx2, by2 = cx + box_w // 2, cy + box_h // 2
    bracket_len = 40  # Length of each corner bracket arm

    # Top-left corner
    cv2.line(frozen, (bx1, by1), (bx1 + bracket_len, by1), green_accent, 2)
    cv2.line(frozen, (bx1, by1), (bx1, by1 + bracket_len), green_accent, 2)
    # Top-right corner
    cv2.line(frozen, (bx2, by1), (bx2 - bracket_len, by1), green_accent, 2)
    cv2.line(frozen, (bx2, by1), (bx2, by1 + bracket_len), green_accent, 2)
    # Bottom-left corner
    cv2.line(frozen, (bx1, by2), (bx1 + bracket_len, by2), green_accent, 2)
    cv2.line(frozen, (bx1, by2), (bx1, by2 - bracket_len), green_accent, 2)
    # Bottom-right corner
    cv2.line(frozen, (bx2, by2), (bx2 - bracket_len, by2), green_accent, 2)
    cv2.line(frozen, (bx2, by2), (bx2, by2 - bracket_len), green_accent, 2)

    # Small crosshair at center
    cv2.line(frozen, (cx - 10, cy), (cx + 10, cy), green_accent, 1)
    cv2.line(frozen, (cx, cy - 10), (cx, cy + 10), green_accent, 1)

    # =================================================================
    # SEMI-TRANSPARENT GREEN INFO PANEL (bottom third)
    # =================================================================
    overlay = frozen.copy()
    bar_h = 180
    bar_y = height - bar_h - 20
    cv2.rectangle(overlay, (0, bar_y), (width, bar_y + bar_h), (10, 40, 10), -1)
    cv2.addWeighted(overlay, 0.6, frozen, 0.4, 0, frozen)

    # Border lines
    cv2.line(frozen, (0, bar_y), (width, bar_y), green_accent, 2)
    cv2.line(frozen, (0, bar_y + bar_h), (width, bar_y + bar_h), green_accent, 2)

    # --- Line 1: Override header ---
    line1 = ">> SYSTEM OVERRIDE: PATIENT ID CONFIRMED <<"
    sz1 = cv2.getTextSize(line1, font, 0.65, 2)[0]
    x1 = (width - sz1[0]) // 2
    cv2.putText(frozen, line1, (x1, bar_y + 35), font, 0.65, green_accent, 2, cv2.LINE_AA)

    # --- Line 2: Patient name ---
    line2 = f"PATIENT: {patient_name}"
    sz2 = cv2.getTextSize(line2, font, 0.55, 1)[0]
    x2 = (width - sz2[0]) // 2
    cv2.putText(frozen, line2, (x2, bar_y + 70), font, 0.55, white, 1, cv2.LINE_AA)

    # --- Line 3: Blood Type ---
    line3 = f"BLOOD TYPE: {blood_type}"
    sz3 = cv2.getTextSize(line3, font, 0.55, 1)[0]
    x3 = (width - sz3[0]) // 2
    cv2.putText(frozen, line3, (x3, bar_y + 105), font, 0.55, cyan, 1, cv2.LINE_AA)

    # --- Line 4: Medical History ---
    line4 = f"HISTORY: {history}"
    sz4 = cv2.getTextSize(line4, font, 0.5, 1)[0]
    x4 = (width - sz4[0]) // 2
    cv2.putText(frozen, line4, (x4, bar_y + 135), font, 0.5, white, 1, cv2.LINE_AA)

    # --- Line 5: Assessment ---
    line5 = ">> EHR CROSS-REFERENCE COMPLETE <<"
    sz5 = cv2.getTextSize(line5, font, 0.5, 1)[0]
    x5 = (width - sz5[0]) // 2
    cv2.putText(frozen, line5, (x5, bar_y + 165), font, 0.5, green_accent, 1, cv2.LINE_AA)

    # --- Hold the frozen frame ---
    print(f"[Main] >> ID FREEZE: {patient_name} — holding for {ID_FREEZE_DURATION}s")
    freeze_start = time.time()
    while (time.time() - freeze_start) < ID_FREEZE_DURATION:
        cv2.imshow("ER ZERO LATENCY - Smart Triage Copilot", frozen)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            return

    print("[Main] >> ID FREEZE complete — resuming playback.")


# =================================================================
# CINEMATIC HELPER — Diagnostic Freeze (Second Freeze)
# =================================================================

def _show_diagnostic_freeze_overlay(last_frame, width, height, llm_engine):
    """
    End-of-video Diagnostic Freeze: waits for the LLM insight to arrive,
    then displays a massive red overlay with the Mistral analysis for
    DIAGNOSTIC_FREEZE_DURATION seconds so judges can read the report.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    red_accent = (0, 0, 220)           # BGR — alert red
    white = (230, 230, 230)
    dark_red = (0, 0, 40)

    # --- Phase 1: Waiting spinner — hold on last frame until LLM responds ---
    print("[Main] >> DIAGNOSTIC FREEZE: Waiting for LLM insight...")
    waiting_start = time.time()
    MAX_WAIT = 15.0  # Safety cap — don't wait forever

    while (time.time() - waiting_start) < MAX_WAIT:
        insight = llm_engine.get_latest_insight()
        if insight:
            break

        # Draw a "waiting" indicator on the last frame
        waiting_frame = last_frame.copy()
        elapsed = time.time() - waiting_start
        dots = "." * (int(elapsed * 2) % 4)
        wait_text = f">> DIAGNOSTIC AI PROCESSING{dots} <<"
        sz = cv2.getTextSize(wait_text, font, 0.7, 2)[0]
        wx = (width - sz[0]) // 2
        wy = height - 60
        cv2.putText(waiting_frame, wait_text, (wx, wy), font, 0.7, red_accent, 2, cv2.LINE_AA)
        cv2.imshow("ER ZERO LATENCY - Smart Triage Copilot", waiting_frame)
        if cv2.waitKey(100) & 0xFF == ord('q'):
            return
    else:
        # Timed out — use fallback
        insight = "[TIMEOUT] LLM analysis did not complete in time."

    # --- Phase 2: Display the full LLM diagnostic overlay ---
    print(f"[Main] >> DIAGNOSTIC FREEZE: Insight received — displaying for {DIAGNOSTIC_FREEZE_DURATION}s")

    frozen = last_frame.copy()

    # --- Massive red overlay across bottom half ---
    overlay = frozen.copy()
    bar_h = height // 2
    bar_y = height - bar_h
    cv2.rectangle(overlay, (0, bar_y), (width, height), dark_red, -1)
    cv2.addWeighted(overlay, 0.75, frozen, 0.25, 0, frozen)

    # Red border lines
    cv2.line(frozen, (0, bar_y), (width, bar_y), red_accent, 3)
    cv2.line(frozen, (0, height - 1), (width, height - 1), red_accent, 3)

    # --- Header ---
    header = ">> MISTRAL AI DIAGNOSTIC REPORT <<"
    sz_h = cv2.getTextSize(header, font, 0.75, 2)[0]
    hx = (width - sz_h[0]) // 2
    cv2.putText(frozen, header, (hx, bar_y + 40), font, 0.75, red_accent, 2, cv2.LINE_AA)

    # --- Separator line ---
    cv2.line(frozen, (40, bar_y + 55), (width - 40, bar_y + 55), red_accent, 1)

    # --- Wrap and render the LLM insight text ---
    margin = 50
    max_chars_per_line = (width - 2 * margin) // 11  # approx chars per line at scale 0.5
    words = insight.split()
    lines = []
    current_line = ""
    for word in words:
        if len(current_line) + len(word) + 1 <= max_chars_per_line:
            current_line += (" " if current_line else "") + word
        else:
            lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)

    text_y = bar_y + 90
    for line in lines[:6]:  # Cap at 6 lines to prevent overflow
        cv2.putText(frozen, line, (margin, text_y), font, 0.5, white, 1, cv2.LINE_AA)
        text_y += 28

    # --- Footer ---
    footer = "ANALYSIS COMPLETE — AWAITING PHYSICIAN REVIEW"
    sz_f = cv2.getTextSize(footer, font, 0.45, 1)[0]
    fx = (width - sz_f[0]) // 2
    cv2.putText(frozen, footer, (fx, height - 25), font, 0.45, red_accent, 1, cv2.LINE_AA)

    # --- Hold for judges to read ---
    freeze_start = time.time()
    while (time.time() - freeze_start) < DIAGNOSTIC_FREEZE_DURATION:
        cv2.imshow("ER ZERO LATENCY - Smart Triage Copilot", frozen)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            return

    print("[Main] >> DIAGNOSTIC FREEZE complete — exiting demo.")


if __name__ == "__main__":
    main()