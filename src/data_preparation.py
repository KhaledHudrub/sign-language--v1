# ======================================================
# المرحلة الثانية: تجهيز البيانات
# src/data_preparation.py
# ======================================================
# هذا الملف يقوم بـ:
# 1. قراءة صور الداتاسيت
# 2. استخراج نقاط اليد (Landmarks) باستخدام MediaPipe
# 3. حفظ البيانات جاهزة للتدريب
# ======================================================

import cv2
import mediapipe as mp
import numpy as np
import os
import json
from pathlib import Path

class DataPreparator:
    """
    هذا الكلاس مسؤول عن تجهيز بيانات التدريب.
    يأخذ صور الحروف ويحوّلها إلى نقاط يد (21 نقطة × 3 إحداثيات)
    وهذا ما سيتعلمه النموذج لاحقاً.
    """
    
    def __init__(self, data_dir: str, output_dir: str):
        """
        data_dir: المجلد الذي يحتوي على صور الداتاسيت
        output_dir: المجلد الذي سيُحفظ فيه الناتج المعالج
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # تهيئة MediaPipe للكشف عن اليد
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,      # True لأننا نعالج صوراً ثابتة وليس فيديو
            max_num_hands=1,             # نريد يداً واحدة فقط
            min_detection_confidence=0.5  # درجة الثقة الدنيا للكشف
        )
    
    def extract_landmarks(self, image_path: str):
        """
        يستخرج نقاط اليد الـ 21 من صورة واحدة.
        
        كيف يعمل MediaPipe؟
        - يكشف اليد في الصورة
        - يضع 21 نقطة على مفاصل الأصابع والرسغ
        - كل نقطة لها إحداثيات x, y, z
        - إجمالي: 21 × 3 = 63 رقماً يمثلون شكل اليد
        
        مثال على النقاط:
        نقطة 0 = الرسغ
        نقطة 4 = طرف الإبهام
        نقطة 8 = طرف السبابة
        ...إلخ
        """
        # قراءة الصورة
        image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return None
        
        # تحويل من BGR (تنسيق OpenCV) إلى RGB (تنسيق MediaPipe)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # معالجة الصورة واستخراج نقاط اليد
        results = self.hands.process(image_rgb)
        
        # إذا لم يتم اكتشاف يد، ارجع None
        if not results.multi_hand_landmarks:
            return None
        
        # استخراج النقاط الـ 21
        landmarks = results.multi_hand_landmarks[0]  # أول يد مكتشفة
        
        # تحويل النقاط إلى قائمة أرقام
        # نقوم بـ "تطبيع" الإحداثيات بطرح موضع الرسغ
        # هذا يجعل النموذج يتعلم شكل اليد بغض النظر عن موقعها في الصورة
        
        # نقطة الرسغ (النقطة رقم 0)
        wrist = landmarks.landmark[0]
        
        landmark_list = []
        for point in landmarks.landmark:
            # نطرح موضع الرسغ لجعل الإحداثيات نسبية
            landmark_list.extend([
                point.x - wrist.x,  # الإحداثي الأفقي (نسبي)
                point.y - wrist.y,  # الإحداثي الرأسي (نسبي)
                point.z - wrist.z   # العمق (نسبي)
            ])
        
        return landmark_list  # 63 رقماً
    
    def prepare_dataset(self):
        """
        يعالج جميع صور الداتاسيت ويحوّلها إلى بيانات تدريب.
        
        الناتج:
        - X: مصفوفة الميزات (كل صف = 63 رقم يمثل يداً)
        - y: مصفوفة التسميات (رقم يمثل الحرف)
        - labels: قاموس يربط رقم التسمية بالحرف العربي
        """
        print("🔄 جاري تجهيز البيانات...")
        
        X = []  # ستحتوي على نقاط اليد
        y = []  # ستحتوي على أرقام الحروف
        labels = {}  # قاموس: رقم → حرف
        
        # الحصول على قائمة المجلدات (كل مجلد = حرف)
        class_dirs = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        
        if not class_dirs:
            print("❌ لم يتم العثور على مجلدات في مجلد البيانات!")
            print(f"   تأكد من وضع الداتاسيت في: {self.data_dir}")
            return None, None, None
        
        print(f"📁 تم العثور على {len(class_dirs)} حرفاً")
        
        # معالجة كل حرف
        for class_idx, class_dir in enumerate(class_dirs):
            class_name = class_dir.name  # اسم الحرف (مثل "أ", "ب"...)
            labels[class_idx] = class_name
            
            print(f"  ⏳ معالجة حرف: {class_name}", end="")
            
            # الحصول على جميع صور هذا الحرف
            image_files = list(class_dir.glob("*.jpg")) + \
                         list(class_dir.glob("*.png")) + \
                         list(class_dir.glob("*.jpeg"))
            
            success_count = 0
            for image_path in image_files:
                landmarks = self.extract_landmarks(image_path)
                if landmarks:
                    X.append(landmarks)
                    y.append(class_idx)
                    success_count += 1
            
            print(f" → {success_count}/{len(image_files)} صورة تمت معالجتها")
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"\n✅ تم تجهيز البيانات:")
        print(f"   عدد العينات: {len(X)}")
        print(f"   شكل المدخلات: {X.shape}")
        print(f"   عدد الحروف: {len(labels)}")
        
        # حفظ البيانات
        self._save_data(X, y, labels)
        
        return X, y, labels
    
    def _save_data(self, X, y, labels):
        """حفظ البيانات المعالجة لاستخدامها لاحقاً"""
        np.save(self.output_dir / "X.npy", X)
        np.save(self.output_dir / "y.npy", y)
        
        with open(self.output_dir / "labels.json", "w", encoding="utf-8") as f:
            json.dump(labels, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 تم حفظ البيانات في: {self.output_dir}")
    
    def load_prepared_data(self):
        """تحميل البيانات التي تم تجهيزها مسبقاً"""
        X = np.load(self.output_dir / "X.npy")
        y = np.load(self.output_dir / "y.npy")
        
        with open(self.output_dir / "labels.json", "r", encoding="utf-8") as f:
            labels = json.load(f)
        
        # تحويل مفاتيح القاموس إلى أرقام
        labels = {int(k): v for k, v in labels.items()}
        
        return X, y, labels


# ======================================================
# كيفية تشغيل هذا الملف
# ======================================================
if __name__ == "__main__":
    # تحديد مسارات البيانات
    preparator = DataPreparator(
        data_dir="data/raw",        # مجلد الداتاسيت الخام
        output_dir="data/processed"  # مجلد البيانات المعالجة
    )
    
    # تجهيز البيانات
    X, y, labels = preparator.prepare_dataset()
    
    if X is not None:
        print("\n🎉 تم تجهيز البيانات بنجاح!")
        print("الخطوة التالية: شغّل train_model.py")
