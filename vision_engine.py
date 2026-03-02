import cv2
import math
import mediapipe as mp

class VisionEngine:
    # =====================================================================
    # PROXIMITY FILTER THRESHOLD (easily adjustable)
    # Person must occupy at least this fraction of frame height to be tracked.
    # 0.35 = 35% of frame. Increase to be stricter, decrease to be looser.
    # =====================================================================
    MIN_BODY_HEIGHT_RATIO = 0.35

    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        # عداد اللقطات لمنع الارتجاف
        self.critical_consecutive_frames = 0

    def _get_body_height_ratio(self, landmarks):
        """
        Calculate the relative vertical height of the detected person
        using the nose (landmark 0) and the lowest visible ankle
        (landmarks 27, 28). Returns a ratio from 0.0 to 1.0 representing
        how much of the frame the person occupies vertically.

        This is a zero-compute geometry check — no ML inference needed.
        """
        nose = landmarks[self.mp_pose.PoseLandmark.NOSE.value]
        l_ankle = landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value]
        r_ankle = landmarks[self.mp_pose.PoseLandmark.RIGHT_ANKLE.value]

        # Use the lowest visible ankle (highest y value in normalized coords)
        lowest_ankle_y = max(l_ankle.y, r_ankle.y)

        # Body height = distance from nose to lowest ankle (in normalized 0-1 space)
        body_height = abs(lowest_ankle_y - nose.y)
        return body_height

    def process_frame(self, frame, original_frame=None):
        """
        Run pose detection on `frame` (expected to be downscaled for speed).
        Draw skeleton and compute posture on `original_frame` (hi-res) if provided.

        MediaPipe landmarks are normalized 0.0-1.0, so they map correctly
        to any resolution — no manual coordinate scaling needed.
        """
        # Use original_frame for output if available, otherwise use inference frame
        output_frame = original_frame if original_frame is not None else frame

        # Run MediaPipe inference on the (smaller) frame for speed
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(frame_rgb)
        
        is_critical = False
        
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark

            # =============================================================
            # PROXIMITY / DEPTH FILTER — reject background people
            # =============================================================
            body_ratio = self._get_body_height_ratio(landmarks)
            if body_ratio < self.MIN_BODY_HEIGHT_RATIO:
                self.critical_consecutive_frames = 0 # تصفير العداد إذا كان المريض بعيداً
                return output_frame, False
            
            # --- Person is close enough — proceed with full analysis ---

            # --- Medical Logic (uses normalized coords — resolution independent) ---
            l_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value]
            r_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST.value]
            l_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
            r_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
            
            # Check if EITHER wrist is exceptionally close to EITHER shoulder
            distances = [
                math.hypot(l_wrist.x - l_shoulder.x, l_wrist.y - l_shoulder.y),
                math.hypot(l_wrist.x - r_shoulder.x, l_wrist.y - r_shoulder.y),
                math.hypot(r_wrist.x - l_shoulder.x, r_wrist.y - l_shoulder.y),
                math.hypot(r_wrist.x - r_shoulder.x, r_wrist.y - r_shoulder.y)
            ]
            min_wrist_shoulder_dist = min(distances)
            
            # Exceptionally small distance indicates hands clutching upper chest
            hands_clutching_chest = min_wrist_shoulder_dist < 0.18
            
            # 1. DEBOUNCER LOGIC (مضاد الارتجاف)
            if hands_clutching_chest:
                self.critical_consecutive_frames += 1
            else:
                self.critical_consecutive_frames = 0

            # نطلق الإنذار فقط إذا استمرت وضعية الخطر لـ 4 إطارات متتالية
            if self.critical_consecutive_frames >= 4:
                is_critical = True

            # =============================================================
            # 2. CYBERPUNK FACE RETICLE (تأثير تتبع الوجه)
            # =============================================================
            h, w, _ = output_frame.shape
            nose = landmarks[self.mp_pose.PoseLandmark.NOSE.value]
            
            # تحويل الإحداثيات للبيكسل
            nx, ny = int(nose.x * w), int(nose.y * h)
            
            # حجم المربع ديناميكي بناءً على عرض الأكتاف ليعطي واقعية
            shoulder_dist = abs(l_shoulder.x - r_shoulder.x) * w
            box_size = int(max(shoulder_dist * 0.6, 60)) 
            
            half_box = box_size // 2
            top_left = (nx - half_box, ny - half_box - 20)
            bottom_right = (nx + half_box, ny + half_box - 20)
            
            color = (0, 255, 0) # لون نيون أخضر
            thickness = 2
            line_len = int(box_size * 0.25) # طول زوايا المربع
            
            # رسم الزوايا الأربعة [ ]
            # أعلى اليسار
            cv2.line(output_frame, top_left, (top_left[0] + line_len, top_left[1]), color, thickness)
            cv2.line(output_frame, top_left, (top_left[0], top_left[1] + line_len), color, thickness)
            # أعلى اليمين
            cv2.line(output_frame, (bottom_right[0], top_left[1]), (bottom_right[0] - line_len, top_left[1]), color, thickness)
            cv2.line(output_frame, (bottom_right[0], top_left[1]), (bottom_right[0], top_left[1] + line_len), color, thickness)
            # أسفل اليسار
            cv2.line(output_frame, (top_left[0], bottom_right[1]), (top_left[0] + line_len, bottom_right[1]), color, thickness)
            cv2.line(output_frame, (top_left[0], bottom_right[1]), (top_left[0], bottom_right[1] - line_len), color, thickness)
            # أسفل اليمين
            cv2.line(output_frame, bottom_right, (bottom_right[0] - line_len, bottom_right[1]), color, thickness)
            cv2.line(output_frame, bottom_right, (bottom_right[0], bottom_right[1] - line_len), color, thickness)
            
            # كتابة ID LOCK فوق المربع
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(output_frame, "ID LOCK", (top_left[0], top_left[1] - 8), font, 0.4, color, 1, cv2.LINE_AA)

            # --- Draw Skeleton ---
            # Draw skeleton on the HIGH-RES output frame
            if is_critical:
                # Draw RED skeleton for critical events
                red_spec = self.mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=3, circle_radius=3)
                self.mp_drawing.draw_landmarks(
                    output_frame,
                    results.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=red_spec,
                    connection_drawing_spec=red_spec
                )
            else:
                self.mp_drawing.draw_landmarks(
                    output_frame,
                    results.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
                )

        else:
            # تصفير العداد إذا لم يظهر أي شخص في الكاميرا
            self.critical_consecutive_frames = 0

        return output_frame, is_critical

    def release(self):
        self.pose.close()