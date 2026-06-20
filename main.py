# ======================================================
# المرحلة الخامسة: النظام الرئيسي - الوقت الفعلي
# main.py
# ======================================================
# هذا هو الملف الرئيسي الذي تشغّله لتجربة النظام.
# يجمع كل المكونات معاً في واجهة بصرية كاملة.
# ======================================================

import cv2
import numpy as np
import time
from pathlib import Path

from src.gesture_detector import GestureDetector

import arabic_reshaper
from bidi.algorithm import get_display

from PIL import Image, ImageDraw, ImageFont
def draw_arabic_text(frame, text, position, color=(255,255,255), size=32):
    img_pil = Image.fromarray(frame)
    draw = ImageDraw.Draw(img_pil)

    text = get_display(arabic_reshaper.reshape(text))

    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", size)

    draw.text(
        position,
        text,
        font=font,
        fill=(color[2], color[1], color[0])
    )

    return np.array(img_pil)


class ArabicSignLanguageSystem:
    """
    النظام الرئيسي للتعرف على لغة الإشارة العربية.
    
    الواجهة تعرض:
    - صورة الكاميرا مع نقاط اليد
    - الحرف المكتشف حالياً
    - شريط تقدم التأكيد
    - النص المتراكم (الكلمات والجملة)
    - تعليمات الاستخدام
    """
    
    # ألوان الواجهة (BGR)
    COLOR_BG = (20, 20, 20)          # خلفية داكنة
    COLOR_WHITE = (255, 255, 255)
    COLOR_GREEN = (0, 200, 100)
    COLOR_YELLOW = (0, 220, 255)
    COLOR_BLUE = (255, 150, 50)
    COLOR_RED = (50, 50, 220)
    COLOR_GRAY = (150, 150, 150)
    
    def __init__(self):
        # المسارات
        model_path = "models/arabic_sign_model.h5"
        labels_path = "models/labels.json"
        norm_mean_path = "models/norm_mean.npy"
        norm_std_path = "models/norm_std.npy"
        
        # التحقق من وجود الملفات
        for path in [model_path, labels_path, norm_mean_path, norm_std_path]:
            if not Path(path).exists():
                print(f"❌ الملف غير موجود: {path}")
                print("تأكد من تشغيل train_model.py أولاً!")
                exit(1)
        
        # تهيئة الكاشف
        self.detector = GestureDetector(
            model_path=model_path,
            labels_path=labels_path,
            norm_mean_path=norm_mean_path,
            norm_std_path=norm_std_path
        )
        
        # متغيرات النص المتراكم
        self.current_word = ""     # الكلمة الحالية
        self.full_sentence = ""    # الجملة الكاملة
        self.last_added_letter = ""
        self.show_shake_msg = False
        self.shake_msg_time = 0
        
        # تاريخ الإضافات للتراجع (Undo)
        self.history = []
    
    def add_letter(self, letter: str):
        """إضافة حرف إلى الكلمة الحالية"""
        self.current_word += letter
        self.last_added_letter = letter
        self.history.append(("letter", letter))
        print(f"✍️  حرف جديد: {letter} | الكلمة: {self.current_word}")
    
    def add_space(self):
        """إضافة مسافة (نهاية الكلمة)"""
        if self.current_word:
            self.full_sentence += self.current_word + " "
            print(f"📝 كلمة كاملة: {self.current_word}")
            print(f"📜 الجملة: {self.full_sentence}")
            self.history.append(("space", self.current_word))
            self.current_word = ""
            self.show_shake_msg = True
            self.shake_msg_time = time.time()
    
    def undo_last(self):
        """التراجع عن آخر إجراء"""
        if not self.history:
            return
        
        action_type, value = self.history.pop()
        
        if action_type == "letter":
            self.current_word = self.current_word[:-1]
        elif action_type == "space":
            # استعادة الكلمة
            sentence_stripped = self.full_sentence.rstrip()
            if " " in sentence_stripped:
                self.full_sentence = sentence_stripped[:sentence_stripped.rfind(" ")+1]
            else:
                self.full_sentence = ""
            self.current_word = value
        
        print(f"↩️  تراجع | الكلمة: {self.current_word} | الجملة: {self.full_sentence}")
        self.detector.current_letter = None
        self.detector.letter_start_time = None
    def clear_all(self):
        """مسح كل شيء"""
        self.current_word = ""
        self.full_sentence = ""
        self.history = []
        print("🗑️  تم مسح كل شيء")
    
    def draw_text_panel(self, frame):
        """
        رسم لوحة النص في أسفل الشاشة.
        يعرض الكلمة الحالية والجملة الكاملة.
        """
        h, w = frame.shape[:2]
        panel_height = 160
        panel_y = h - panel_height
        
        # خلفية اللوحة
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, panel_y), (w, h), (15, 15, 35), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
        # خط فاصل
        cv2.line(frame, (0, panel_y), (w, panel_y), (80, 80, 120), 2)
        
        # عنوان
        cv2.putText(frame, "Arabic Sign Language System",
                   (20, panel_y + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                   self.COLOR_BLUE, 2)
        
        # الكلمة الحالية
        current_display = self.current_word
        frame = draw_arabic_text(
    frame,
    self.current_word,
    (20, panel_y + 40),
    self.COLOR_YELLOW,
    36
)
        
        # الجملة الكاملة
        sentence_display = self.full_sentence + self.current_word
        # إذا الجملة طويلة، نقطع آخر جزء منها
        if len(sentence_display) > 40:
            sentence_display = "..." + sentence_display[-37:]
        
        frame = draw_arabic_text(
    frame,
    sentence_display,
    (20, panel_y + 80),
    self.COLOR_WHITE,
    30
)
        
        # التعليمات
        instructions = "[U]=Undo  [C]=Clear  [Q]=Quit  | Shake hand = Space"
        cv2.putText(frame, instructions,
                   (20, panel_y + 140),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                   self.COLOR_GRAY, 1)
        
        # رسالة الهز
        if self.show_shake_msg:
            if time.time() - self.shake_msg_time < 1.5:
                cv2.putText(frame, "SPACE! New word starting...",
                           (w//2 - 180, panel_y - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                           self.COLOR_GREEN, 2)
            else:
                self.show_shake_msg = False
        
        return frame
    
    def run(self):
        """
        الحلقة الرئيسية للنظام.
        
        في كل إطار:
        1. نقرأ الإطار من الكاميرا
        2. نستخرج نقاط اليد
        3. نتنبأ بالحرف
        4. نتحقق من التأكيد والهز
        5. نرسم كل شيء على الشاشة
        """
        print("\n" + "="*50)
        print("🚀 تشغيل نظام التعرف على الإشارة العربية")
        print("="*50)
        print("\nالتعليمات:")
        print("  - أمسك حرفاً لمدة ثانية → يُضاف")
        print("  - هز يدك → مسافة (نهاية كلمة)")
        print("  - U → تراجع عن آخر حرف")
        print("  - C → مسح كل شيء")
        print("  - Q → خروج")
        print("\n")
        
        # فتح الكاميرا
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ لا يمكن فتح الكاميرا!")
            return
        
        # ضبط دقة الكاميرا
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        fps_time = time.time()
        fps_counter = 0
        fps = 0
        
        print("✅ الكاميرا تعمل! ابدأ الآن...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ خطأ في قراءة الإطار")
                break
            
            # عكس الصورة أفقياً (مثل المرآة - أطبيعي للمستخدم)
            frame = cv2.flip(frame, 1)
            
            # استخراج نقاط اليد
            landmarks, results, wrist_x = \
                self.detector.extract_landmarks_from_frame(frame)
            
            current_letter = None
            confidence = 0.0
            elapsed_ratio = 0.0
            is_shake = False
            
            if landmarks and wrist_x is not None:
                # التنبؤ بالحرف
                current_letter, confidence = \
                    self.detector.predict_letter(landmarks)
                
                # تحقق من التأكيد
                confirmed, elapsed_ratio = \
                    self.detector.check_letter_confirmed(current_letter, confidence)
                
                if confirmed:
                    self.add_letter(current_letter)
                
                # تحقق من الهز
                is_shake = self.detector.check_shake(wrist_x)
                if is_shake:
                    self.add_space()
            else:
                # لا يد مكتشفة → أعد ضبط حالة التأكيد
                self.detector.current_letter = None
                self.detector.letter_start_time = None
            
            # رسم المعلومات على الإطار
            frame = self.detector.draw_on_frame(
                frame, results,
                current_letter, confidence,
                elapsed_ratio, is_shake
            )
            
            # رسم لوحة النص
            frame = self.draw_text_panel(frame)
            
            # حساب FPS
            fps_counter += 1
            if time.time() - fps_time >= 1.0:
                fps = fps_counter
                fps_counter = 0
                fps_time = time.time()
            
            cv2.putText(frame, f"FPS: {fps}",
                       (frame.shape[1] - 120, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                       self.COLOR_GRAY, 2)
            
            # عرض الإطار
            cv2.imshow("Arabic Sign Language System", frame)
            
            # معالجة اضغطات المفاتيح
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:
                break

            elif key == ord('u'):
                print("U pressed")
                self.undo_last()

            elif key == ord('c'):
                self.clear_all()
        
        # تنظيف
        cap.release()
        cv2.destroyAllWindows()
        self.detector.release()
        
        # عرض الجملة النهائية
        final_text = (self.full_sentence + self.current_word).strip()
        print(f"\n{'='*50}")
        print(f"📝 الجملة النهائية: {final_text}")
        print(f"{'='*50}")


# ======================================================
# نقطة البداية
# ======================================================
if __name__ == "__main__":
    system = ArabicSignLanguageSystem()
    system.run()
