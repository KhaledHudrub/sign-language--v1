# ======================================================
# المرحلة الرابعة: كاشف الحركات (Real-time Detector)
# src/gesture_detector.py
# ======================================================
# هذا الملف مسؤول عن:
# 1. الكشف عن اليد في الإطار الحالي من الكاميرا
# 2. التعرف على الحرف
# 3. تأكيد الحرف بعد ثانية واحدة من الثبات
# 4. اكتشاف حركة هز اليد (لوضع مسافة بين الكلمات)
# ======================================================

import cv2
import mediapipe as mp
import numpy as np
import time
import json
from pathlib import Path
from collections import deque
import tensorflow as tf


class GestureDetector:
    """
    كاشف الحركات في الوقت الفعلي.
    
    منطق التأكيد:
    - يجب أن يظل نفس الحرف مكتشفاً لمدة CONFIRM_SECONDS ثوانٍ
    - إذا تغير الحرف، تبدأ العدادة من جديد
    - هذا يمنع إضافة حروف خاطئة
    
    منطق اكتشاف الهز:
    - نتتبع موضع الرسغ (نقطة 0) في آخر N إطار
    - نحسب كمية الحركة الجانبية (في اتجاه x)
    - إذا تجاوزت عتبة معينة → هز يد ← مسافة بين كلمتين
    """
    
    # ثوابت النظام
    CONFIRM_SECONDS = 0.5      # ثانية واحدة للتأكيد
    CONFIDENCE_THRESHOLD = 0.85  # درجة الثقة الدنيا (80%)
    
    # ثوابت اكتشاف الهز
    SHAKE_HISTORY = 30         # نتتبع آخر 20 إطار
    SHAKE_THRESHOLD = 0.15     # عتبة الحركة الجانبية (بوحدات نسبية)
    SHAKE_MIN_CHANGES = 8     # عدد التغييرات الاتجاهية الدنيا للاعتبار هزاً
    SHAKE_COOLDOWN = 2       # ثواني تجاهل بعد اكتشاف الهز
    
    def __init__(self, model_path: str, labels_path: str, 
                 norm_mean_path: str, norm_std_path: str):
        """
        تحميل النموذج والإعدادات
        """
        print("🔧 تهيئة كاشف الحركات...")
        
        # تحميل النموذج المدرّب
        self.model = tf.keras.models.load_model(model_path)
        
        # تحميل قاموس الحروف
        with open(labels_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.labels = {int(k): v for k, v in raw.items()}
        
        # تحميل معاملات التطبيع (نفس القيم المستخدمة في التدريب)
        self.norm_mean = np.load(norm_mean_path)
        self.norm_std = np.load(norm_std_path)
        
        # تهيئة MediaPipe للفيديو الحي
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,      # False للفيديو الحي (أسرع)
            model_complexity=0,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6   # درجة تتبع الحركة
        )
        
        # متغيرات حالة النظام
        self.current_letter = None           # الحرف المكتشف حالياً
        self.letter_start_time = None        # وقت بداية اكتشاف الحرف
        self.last_confirmed_letter = None    # آخر حرف تم تأكيده
        self.last_shake_time = 0             # وقت آخر هز مكتشف
        
        # تاريخ موضع الرسغ لاكتشاف الهز
        self.wrist_x_history = deque(maxlen=self.SHAKE_HISTORY)
        
        print("✅ تم تهيئة الكاشف بنجاح!")
    
    def extract_landmarks_from_frame(self, frame):
        """
        استخراج نقاط اليد من إطار الكاميرا.
        
        يعيد:
        - landmarks_data: قائمة بـ 63 رقم (أو None إذا لم تُكتشف يد)
        - results: نتائج MediaPipe (للرسم لاحقاً)
        - wrist_x: موضع الرسغ الأفقي (للهز)
        """
        # تحويل للـ RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False  # تحسين الأداء
        
        results = self.hands.process(frame_rgb)
        
        if not results.multi_hand_landmarks:
            return None, results, None
        
        landmarks = results.multi_hand_landmarks[0]
        wrist = landmarks.landmark[0]
        
        landmark_list = []
        for point in landmarks.landmark:
            landmark_list.extend([
                point.x - wrist.x,
                point.y - wrist.y,
                point.z - wrist.z
            ])
        
        return landmark_list, results, wrist.x
    
    def predict_letter(self, landmarks_data):
        """
        التنبؤ بالحرف من نقاط اليد.
        
        يعيد:
        - letter: الحرف المتوقع
        - confidence: درجة الثقة (0 إلى 1)
        """
        # تحويل إلى مصفوفة وتطبيع
        X = np.array(landmarks_data).reshape(1, -1)
        X_norm = (X - self.norm_mean) / self.norm_std
        
        # التنبؤ
        predictions = self.model.predict(X_norm, verbose=0)[0]
        
        # الحصول على أعلى احتمال
        class_idx = np.argmax(predictions)
        confidence = predictions[class_idx]
        letter = self.labels[class_idx]
        
        return letter, confidence
    
    def check_letter_confirmed(self, current_letter, confidence):
        """
        تحقق مما إذا تم تأكيد الحرف (ثبت لمدة ثانية كاملة).
        
        المنطق:
        1. إذا اكتشفنا حرفاً جديداً → ابدأ العداد
        2. إذا استمر نفس الحرف لمدة CONFIRM_SECONDS → أكّده
        3. إذا تغير الحرف → أعد ضبط العداد
        
        يعيد: (confirmed, elapsed_time)
        - confirmed: True إذا تم التأكيد
        - elapsed_time: كم من الوقت مضى (للشريط التقدمي)
        """
        now = time.time()
        
        # إذا الثقة منخفضة → لا حرف
        if confidence < self.CONFIDENCE_THRESHOLD:
            self.current_letter = None
            self.letter_start_time = None
            return False, 0.0
        
        # إذا تغير الحرف → أعد ضبط العداد
        if current_letter != self.current_letter:
            self.current_letter = current_letter
            self.letter_start_time = now
            return False, 0.0
        
        # احسب كم من الوقت مضى
        elapsed = now - self.letter_start_time
        
        # هل مرّت ثانية كاملة؟
        if elapsed >= self.CONFIRM_SECONDS:
            # تأكيد الحرف فقط إذا لم يكن هو نفس آخر حرف مؤكد
            # (لمنع تكرار نفس الحرف باستمرار)
                self.letter_start_time = now
                return True, 1.0
        
        return False, min(elapsed / self.CONFIRM_SECONDS, 1.0)
    
    def check_shake(self, wrist_x):
        """
        تحقق مما إذا كان المستخدم يهز يده.
        
        الخوارزمية:
        1. احفظ موضع الرسغ الأفقي في كل إطار
        2. احسب كمية التغيير الاتجاهي (يمين ← يسار → يمين)
        3. إذا كانت التغييرات الاتجاهية كافية → هز!
        
        يعيد: True إذا تم اكتشاف هز
        """
        now = time.time()
        
        # احترم فترة التجاهل بعد الهز
        if now - self.last_shake_time < self.SHAKE_COOLDOWN:
            return False
        
        self.wrist_x_history.append(wrist_x)
        
        # نحتاج على الأقل نصف التاريخ لاتخاذ قرار
        if len(self.wrist_x_history) < self.SHAKE_HISTORY // 2:
            return False
        
        positions = list(self.wrist_x_history)
        
        # حساب التغييرات الاتجاهية
        direction_changes = 0
        prev_direction = 0
        
        for i in range(1, len(positions)):
            diff = positions[i] - positions[i-1]
            
            if abs(diff) > self.SHAKE_THRESHOLD / self.SHAKE_HISTORY:
                current_direction = 1 if diff > 0 else -1
                
                if prev_direction != 0 and current_direction != prev_direction:
                    direction_changes += 1
                
                prev_direction = current_direction
        
        # هل هناك هز كافٍ؟
        if direction_changes >= self.SHAKE_MIN_CHANGES:
            self.last_shake_time = now
            self.last_confirmed_letter = None  # السماح بتأكيد نفس الحرف بعد المسافة
            self.wrist_x_history.clear()
            return True
        
        return False
    
    def draw_on_frame(self, frame, results, letter, confidence,
                      elapsed_ratio, is_shake=False):
        """
        رسم المعلومات على إطار الكاميرا.
        
        يرسم:
        - نقاط اليد والاتصالات
        - الحرف المكتشف
        - شريط تقدم التأكيد
        - رسالة الهز إذا تم اكتشافه
        """
        h, w = frame.shape[:2]
        
        # رسم نقاط اليد
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )
        
        # خلفية شفافة للنصوص
        overlay = frame.copy()
        
        # صندوق المعلومات في الأعلى
        cv2.rectangle(overlay, (0, 0), (w, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        if letter:
            # عرض الحرف المكتشف
            # ملاحظة: دعم العربية في OpenCV محدود، نستخدم الإنجليزية هنا
            # في النسخة المتقدمة يمكن استخدام PIL لدعم العربية
            cv2.putText(frame, f"Letter: {letter}",
                       (20, 45), cv2.FONT_HERSHEY_SIMPLEX,
                       1.2, (0, 255, 255), 2)
            
            cv2.putText(frame, f"Confidence: {confidence:.0%}",
                       (20, 85), cv2.FONT_HERSHEY_SIMPLEX,
                       0.8, (200, 200, 200), 2)
            
            # شريط التقدم
            bar_width = int(300 * elapsed_ratio)
            bar_color = (0, 255, 0) if elapsed_ratio >= 1.0 else (0, 165, 255)
            cv2.rectangle(frame, (20, 95), (320, 115), (50, 50, 50), -1)
            if bar_width > 0:
                cv2.rectangle(frame, (20, 95), (20 + bar_width, 115), bar_color, -1)
        else:
            cv2.putText(frame, "No hand detected",
                       (20, 55), cv2.FONT_HERSHEY_SIMPLEX,
                       1.0, (100, 100, 100), 2)
        
        # رسالة الهز
        if is_shake:
            cv2.putText(frame, "SPACE ADDED!",
                       (w//2 - 120, h//2),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                       (0, 255, 0), 3)
        
        return frame
    
    def release(self):
        """تحرير الموارد"""
        self.hands.close()
