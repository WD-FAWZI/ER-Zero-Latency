"""
ui_manager.py — Cyberpunk HUD Overlay Engine (v3.0 — Professional Polish)

Premium medical-grade Cyberpunk HUD. Clean, professional palette:
    - Dark Transparent Gray backgrounds (alpha 0.3 glassmorphism)
    - Neon Cyan for borders and primary text
    - Alert Red exclusively for critical events
    - NO magenta/pink — strictly medical professional

Three UI zones: Top Bar, Right EHR Panel, Bottom LLM Panel.
Corner-bracket decorations instead of heavy rectangles.
Smaller text for professional appearance.
"""

import cv2
import numpy as np
import time


class UIManager:
    """
    Renders the Cyberpunk HUD overlay. All panels use cv2.addWeighted
    glassmorphism at alpha=0.3 for sleek transparency.
    """

    def __init__(self, width, height):
        self.width = int(width)
        self.height = int(height)
        self.font = cv2.FONT_HERSHEY_SIMPLEX

        # ==============================================
        # PROFESSIONAL MEDICAL CYBERPUNK PALETTE (BGR)
        # No magenta/pink. Clean cyan + gray + red.
        # ==============================================
        self.C_CYAN         = (255, 220, 0)        # Primary accent: borders, titles, data
        self.C_CYAN_DIM     = (180, 160, 0)        # Subdued cyan for secondary text
        self.C_ALERT_RED    = (60, 60, 255)        # Alert borders, critical status
        self.C_ALERT_YELLOW = (0, 220, 255)        # Warning / LLM title accent
        self.C_GREEN_OK     = (0, 190, 80)         # Stable status, nominal engine
        self.C_WHITE        = (230, 230, 230)      # Body text (slightly off-white)
        self.C_LIGHT_GRAY   = (170, 170, 170)      # Metadata / secondary info
        self.C_MID_GRAY     = (110, 110, 110)      # Dimmed / scanning state
        self.C_DARK_BG      = (18, 14, 18)         # Panel fill (near-black)
        self.C_DIVIDER      = (80, 80, 80)         # Subtle dividers (gray, not magenta)

        # ==============================================
        # GLASSMORPHISM ALPHA (user-specified 0.3)
        # ==============================================
        self.GLASS_ALPHA = 0.30

        # ==============================================
        # LAYOUT CONSTANTS
        # ==============================================
        self.M = 14  # Global margin

        # Right panel
        self.RP_W = 320
        self.RP_X = self.width - self.RP_W - self.M
        self.RP_Y = 52
        self.RP_H = self.height - 68

        # Bottom panel
        self.BP_X = self.M
        self.BP_W = self.RP_X - self.M * 2

        # Corner bracket length (pixels)
        self.CORNER_LEN = 14

    # ==================================================================
    # PUBLIC API
    # ==================================================================

    def draw_hud(self, frame, telemetry, is_critical):
        """Main entry point. Draws all 3 HUD zones onto the frame."""
        frame = self._draw_top_bar(frame, telemetry, is_critical)
        frame = self._draw_right_panel(frame, telemetry, is_critical)

        llm_insight = telemetry.get('llm_insight', '')
        if llm_insight:
            frame = self._draw_bottom_panel(frame, llm_insight)

        # Subtle scanline effect
        sy = int((cv2.getTickCount() / cv2.getTickFrequency() * 100) % self.height)
        cv2.line(frame, (0, sy), (self.width, sy), (40, 40, 40), 1)

        return frame

    # ==================================================================
    # ZONE 1: TOP BAR — Telemetry
    # ==================================================================

    def _draw_top_bar(self, frame, telemetry, is_critical):
        """Slim telemetry strip — neon cyan accent, professional sizing."""
        bx, by = self.M, self.M
        bw = self.RP_X - self.M
        bh = 38

        frame = self._glass_panel(frame, bx, by, bw, bh, self.C_CYAN)

        # Branding (left)
        cv2.putText(frame, "ER ZERO LATENCY",
                    (bx + 8, by + 14), self.font, 0.35, self.C_CYAN, 1, cv2.LINE_AA)
        cv2.putText(frame, "SMART TRIAGE COPILOT v3.0",
                    (bx + 8, by + 30), self.font, 0.28, self.C_DIVIDER, 1, cv2.LINE_AA)

        # Telemetry readouts (right-aligned)
        fps = telemetry.get('fps', 0)
        lat = telemetry.get('latency', 0)
        res = telemetry.get('resolution', '---')
        eng = "ALERT" if is_critical else "NOMINAL"
        eng_c = self.C_ALERT_RED if is_critical else self.C_GREEN_OK

        readout = f"FPS:{fps}  LAT:{lat}ms  RES:{res}  ENG:{eng}"
        ts = cv2.getTextSize(readout, self.font, 0.32, 1)[0]
        cv2.putText(frame, readout,
                    (bx + bw - ts[0] - 8, by + 24),
                    self.font, 0.32, eng_c, 1, cv2.LINE_AA)

        return frame

    # ==================================================================
    # ZONE 2: RIGHT PANEL — Patient EHR
    # ==================================================================

    def _draw_right_panel(self, frame, telemetry, is_critical):
        """Structured EHR sidebar with section boxes and corner brackets."""
        px, py, pw, ph = self.RP_X, self.RP_Y, self.RP_W, self.RP_H

        # Glassmorphic background
        frame = self._glass_panel(frame, px, py, pw, ph, self.C_CYAN)
        # Corner brackets instead of heavy double-rectangle
        self._draw_corners(frame, px, py, pw, ph, self.C_CYAN)

        cx = px + 12      # Content X
        cw = pw - 24      # Content width
        y = py + 10       # Y cursor

        pdata = telemetry.get('patient_data', {})
        pname = telemetry.get('patient_name', 'Scanning...')

        # ---- Title ----
        cv2.putText(frame, "PATIENT EHR PROFILE",
                    (cx, y + 12), self.font, 0.38, self.C_CYAN, 1, cv2.LINE_AA)
        y += 18
        cv2.line(frame, (cx, y), (px + pw - 12, y), self.C_DIVIDER, 1)
        y += 14

        # ---- Identity ----
        display_name = pdata.get('full_name', pname.replace("_", " "))
        status = pdata.get('status', 'SCANNING')
        name_c = self.C_CYAN if status != "SCANNING" else self.C_MID_GRAY
        cv2.putText(frame, display_name,
                    (cx, y), self.font, 0.52, name_c, 1, cv2.LINE_AA)
        y += 18

        mrn = pdata.get('mrn', 'PENDING')
        age = pdata.get('age', '--')
        sex = pdata.get('sex', '--')
        bt = pdata.get('blood_type', '--')
        cv2.putText(frame, f"MRN:{mrn}  Age:{age}  {sex}  BT:{bt}",
                    (cx, y), self.font, 0.30, self.C_LIGHT_GRAY, 1, cv2.LINE_AA)
        y += 18

        # ---- Vitals ----
        y = self._section_box(frame, cx, y, cw, "VITALS", [
            self._vital_str(pdata)
        ], self.C_CYAN)

        # ---- Chief Complaint ----
        cc = pdata.get('chief_complaint', 'Awaiting triage')
        y = self._section_box(frame, cx, y, cw, "CHIEF COMPLAINT",
                               self._wrap(cc, 36), self.C_CYAN)

        # ---- History ----
        hist = pdata.get('history', 'No records')
        y = self._section_box(frame, cx, y, cw, "HISTORY",
                               self._wrap(hist, 36), self.C_CYAN)

        # ---- Medications ----
        meds = pdata.get('medications', 'N/A')
        y = self._section_box(frame, cx, y, cw, "MEDICATIONS",
                               self._wrap(meds, 36), self.C_CYAN)

        # ---- Allergies ----
        alg = pdata.get('allergies', 'N/A')
        y = self._section_box(frame, cx, y, cw, "ALLERGIES",
                               self._wrap(alg, 36), self.C_ALERT_RED)

        # ---- Triage Badge ----
        y += 4
        triage = pdata.get('triage_level', 'UNASSIGNED')
        if status == "CRITICAL":
            b_bg, b_brd, b_txt = (40, 20, 20), self.C_ALERT_RED, self.C_ALERT_RED
        elif status == "STABLE":
            b_bg, b_brd, b_txt = (15, 45, 15), self.C_GREEN_OK, self.C_GREEN_OK
        else:
            b_bg, b_brd, b_txt = (30, 30, 30), self.C_MID_GRAY, self.C_MID_GRAY

        badge_h = 42
        cv2.rectangle(frame, (cx, y), (cx + cw, y + badge_h), b_bg, -1)
        cv2.rectangle(frame, (cx, y), (cx + cw, y + badge_h), b_brd, 1)
        cv2.putText(frame, f"STATUS: {status}",
                    (cx + 8, y + 18), self.font, 0.38, b_txt, 1, cv2.LINE_AA)
        cv2.putText(frame, f"Triage: {triage}",
                    (cx + 8, y + 36), self.font, 0.30, self.C_LIGHT_GRAY, 1, cv2.LINE_AA)

        return frame

    # ==================================================================
    # ZONE 3: BOTTOM PANEL — AI Clinical Insight
    # ==================================================================

    def _draw_bottom_panel(self, frame, insight_text):
        """Wide LLM insight panel with pulsing red alert border."""
        lines = self._wrap(insight_text, 80)
        line_h = 16
        pad = 12
        title_h = 24
        panel_h = title_h + len(lines) * line_h + pad * 2

        px, pw = self.BP_X, self.BP_W
        py = self.height - panel_h - self.M

        # Pulsing border: red ↔ amber
        pulse = (np.sin(time.time() * 3.5) + 1.0) / 2.0
        brd = (
            int(30 + 20 * pulse),
            int(40 * pulse),
            int(255 * (1 - pulse) + 220 * pulse)
        )

        frame = self._glass_panel(frame, px, py, pw, panel_h, brd)
        self._draw_corners(frame, px, py, pw, panel_h, brd)

        # Title
        ty = py + pad + 10
        cv2.putText(frame, ">> AI CLINICAL INSIGHT",
                    (px + pad, ty), self.font, 0.38, self.C_ALERT_YELLOW, 1, cv2.LINE_AA)

        # Pulsing dot
        dot_r = int(3 + 2 * pulse)
        cv2.circle(frame, (px + pad + 200, ty - 3), dot_r, brd, -1)

        # Divider
        dy = ty + 6
        cv2.line(frame, (px + pad, dy), (px + pw - pad, dy), self.C_DIVIDER, 1)

        # Text
        text_y = dy + line_h
        for i, line in enumerate(lines):
            c = self.C_ALERT_YELLOW if i == 0 else self.C_WHITE
            cv2.putText(frame, line,
                        (px + pad, text_y + i * line_h),
                        self.font, 0.32, c, 1, cv2.LINE_AA)

        return frame

    # ==================================================================
    # RENDERING HELPERS
    # ==================================================================

    def _glass_panel(self, frame, x, y, w, h, border_color):
        """
        Glassmorphism panel: alpha=0.3 dark overlay so the video
        shows through prominently. Crisp 1px border on top.
        """
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + w, y + h), self.C_DARK_BG, -1)
        cv2.addWeighted(overlay, self.GLASS_ALPHA, frame, 1.0 - self.GLASS_ALPHA, 0, frame)
        cv2.rectangle(frame, (x, y), (x + w, y + h), border_color, 1)
        return frame

    def _draw_corners(self, frame, x, y, w, h, color):
        """
        Draw corner-bracket decorations instead of heavy full rectangles.
        Four L-shaped brackets at each corner of the panel.
        """
        L = self.CORNER_LEN
        # Top-left
        cv2.line(frame, (x, y), (x + L, y), color, 2)
        cv2.line(frame, (x, y), (x, y + L), color, 2)
        # Top-right
        cv2.line(frame, (x + w, y), (x + w - L, y), color, 2)
        cv2.line(frame, (x + w, y), (x + w, y + L), color, 2)
        # Bottom-left
        cv2.line(frame, (x, y + h), (x + L, y + h), color, 2)
        cv2.line(frame, (x, y + h), (x, y + h - L), color, 2)
        # Bottom-right
        cv2.line(frame, (x + w, y + h), (x + w - L, y + h), color, 2)
        cv2.line(frame, (x + w, y + h), (x + w, y + h - L), color, 2)

    def _section_box(self, frame, x, y, w, title, content_lines, border_color):
        """Compact labeled section box inside the right panel."""
        line_h = 15
        pad = 6
        title_h = 17
        content_h = len(content_lines) * line_h
        box_h = title_h + content_h + pad * 2

        cv2.rectangle(frame, (x, y), (x + w, y + box_h), (22, 18, 22), -1)
        cv2.rectangle(frame, (x, y), (x + w, y + box_h), border_color, 1)

        cv2.putText(frame, title,
                    (x + pad, y + title_h - 3),
                    self.font, 0.30, border_color, 1, cv2.LINE_AA)

        for i, line in enumerate(content_lines):
            ly = y + title_h + pad + i * line_h
            cv2.putText(frame, line,
                        (x + pad, ly),
                        self.font, 0.32, self.C_WHITE, 1, cv2.LINE_AA)

        return y + box_h + 6

    def _vital_str(self, pdata):
        """Format vitals into a compact one-liner."""
        hr = pdata.get('heart_rate', 0)
        sp = pdata.get('spo2', 0)
        bp = pdata.get('blood_pressure', '--/--')
        tp = pdata.get('temperature', '-- C')
        return f"HR:{hr}bpm  SpO2:{sp}%  BP:{bp}  T:{tp}"

    @staticmethod
    def _wrap(text: str, max_c: int) -> list:
        """Word-wrap text into lines of max_c characters."""
        words = text.split()
        lines, cur = [], ""
        for w in words:
            if len(cur) + len(w) + 1 <= max_c:
                cur += (" " if cur else "") + w
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines if lines else [""]
