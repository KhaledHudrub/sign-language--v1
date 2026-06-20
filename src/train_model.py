# ======================================================
# المرحلة الثالثة: بناء وتدريب النموذج
# src/train_model.py
# ======================================================
# هذا الملف يقوم بـ:
# 1. بناء شبكة عصبية (Neural Network)
# 2. تدريبها على بيانات حروف الإشارة
# 3. تقييم دقتها وحفظها
# ======================================================

import numpy as np
import json
import os
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt


class ModelTrainer:
    """
    هذا الكلاس مسؤول عن بناء وتدريب نموذج التعرف على الحروف.
    
    نوع النموذج: شبكة عصبية كثيفة (Dense Neural Network)
    لماذا هذا النوع؟
    - المدخلات هي أرقام (نقاط اليد) وليست صور مباشرة
    - هذا النوع أسرع وأبسط من CNN في حالتنا
    - يعطي نتائج ممتازة مع بيانات MediaPipe
    """
    
    def __init__(self, data_dir: str, models_dir: str):
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.labels = None
    
    def load_data(self):
        """تحميل البيانات المعالجة"""
        print("📂 تحميل البيانات...")
        
        X = np.load(self.data_dir / "X.npy")
        y = np.load(self.data_dir / "y.npy")
        
        with open(self.data_dir / "labels.json", "r", encoding="utf-8") as f:
            self.labels = {int(k): v for k, v in json.load(f).items()}
        
        print(f"✅ تم تحميل {len(X)} عينة لـ {len(self.labels)} حرف")
        return X, y
    
    def prepare_data(self, X, y):
        """
        تجهيز البيانات للتدريب:
        - تقسيم البيانات إلى تدريب (80%) واختبار (20%)
        - تطبيع القيم (Normalization)
        - تحويل التسميات إلى تنسيق one-hot encoding
        """
        print("⚙️  تجهيز البيانات للتدريب...")
        
        num_classes = len(self.labels)
        
        # تقسيم البيانات
        # test_size=0.2 يعني 20% للاختبار و80% للتدريب
        # stratify=y يضمن توزيعاً متساوياً لكل الحروف
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42,  # للحصول على نفس النتائج في كل مرة
            stratify=y
        )
        
        # تطبيع القيم بين -1 و1 (يساعد النموذج على التعلم بشكل أفضل)
        # نحسب المتوسط والانحراف المعياري من بيانات التدريب فقط
        self.mean = X_train.mean(axis=0)
        self.std = X_train.std(axis=0) + 1e-8  # نضيف رقماً صغيراً لتجنب القسمة على صفر
        
        X_train_norm = (X_train - self.mean) / self.std
        X_test_norm = (X_test - self.mean) / self.std
        
        # حفظ معاملات التطبيع لاستخدامها لاحقاً في الوقت الفعلي
        np.save(self.models_dir / "norm_mean.npy", self.mean)
        np.save(self.models_dir / "norm_std.npy", self.std)
        
        # تحويل y إلى one-hot encoding
        # مثال: الحرف رقم 2 يصبح [0, 0, 1, 0, 0, ...]
        y_train_cat = keras.utils.to_categorical(y_train, num_classes)
        y_test_cat = keras.utils.to_categorical(y_test, num_classes)
        
        print(f"  📊 بيانات التدريب: {len(X_train)} عينة")
        print(f"  📊 بيانات الاختبار: {len(X_test)} عينة")
        
        return X_train_norm, X_test_norm, y_train_cat, y_test_cat
    
    def build_model(self, input_shape: int, num_classes: int):
        """
        بناء الشبكة العصبية.
        
        هيكل الشبكة:
        - طبقة الإدخال: 63 رقم (نقاط اليد)
        - طبقة مخفية 1: 256 خلية عصبية + ReLU + Dropout
        - طبقة مخفية 2: 128 خلية عصبية + ReLU + Dropout
        - طبقة مخفية 3: 64 خلية عصبية + ReLU
        - طبقة الإخراج: عدد الحروف + Softmax (يعطي احتمال كل حرف)
        
        ما هو Dropout؟
        - يُطفئ عشوائياً بعض الخلايا أثناء التدريب
        - يمنع النموذج من "الحفظ الصم" (Overfitting)
        - يجعل النموذج أفضل على البيانات الجديدة
        """
        print("🏗️  بناء النموذج...")
        
        model = keras.Sequential([
            # طبقة الإدخال
            layers.Input(shape=(input_shape,)),
            
            # الطبقة المخفية الأولى
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),  # يسرّع التدريب ويجعله أكثر استقراراً
            layers.Dropout(0.4),          # 40% من الخلايا تُطفأ عشوائياً
            
            # الطبقة المخفية الثانية
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),          # 30% Dropout
            
            # الطبقة المخفية الثالثة
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.2),          # 20% Dropout
            
            # طبقة الإخراج - تعطي احتمال كل حرف
            layers.Dense(num_classes, activation='softmax')
        ])
        
        # تجميع النموذج
        model.compile(
            optimizer='adam',                           # خوارزمية التحسين
            loss='categorical_crossentropy',            # دالة الخسارة
            metrics=['accuracy']                        # المقياس الذي نتابعه
        )
        
        # عرض ملخص النموذج
        model.summary()
        
        self.model = model
        return model
    
    def train(self, X_train, X_test, y_train, y_test, epochs=100):
        """
        تدريب النموذج.
        
        epochs: عدد مرات مرور النموذج على كامل البيانات
        batch_size: عدد العينات التي يعالجها النموذج قبل تحديث أوزانه
        
        Callbacks هي وظائف تُنفَّذ أثناء التدريب:
        - EarlyStopping: يوقف التدريب إذا لم تتحسن الدقة
        - ModelCheckpoint: يحفظ أفضل نموذج تلقائياً
        - ReduceLROnPlateau: يخفّض معدل التعلم تلقائياً
        """
        print("🚀 بدء التدريب...")
        
        callbacks = [
            # أوقف التدريب إذا لم تتحسن دقة الاختبار لـ 15 جولة
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            
            # احفظ أفضل نموذج
            keras.callbacks.ModelCheckpoint(
                filepath=str(self.models_dir / "arabic_sign_model.h5"),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            
            # خفّض معدل التعلم إذا توقف التحسن
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,     # اضرب معدل التعلم في 0.5
                patience=7,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate(self, X_test, y_test):
        """تقييم النموذج وعرض النتائج"""
        print("\n📈 تقييم النموذج...")
        
        loss, accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        print(f"  ✅ دقة النموذج على بيانات الاختبار: {accuracy*100:.2f}%")
        print(f"  📉 الخسارة: {loss:.4f}")
        
        return accuracy, loss
    
    def plot_training_history(self, history):
        """رسم منحنيات التدريب"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # منحنى الدقة
        ax1.plot(history.history['accuracy'], label='تدريب', color='blue')
        ax1.plot(history.history['val_accuracy'], label='اختبار', color='red')
        ax1.set_title('دقة النموذج عبر الجولات', fontsize=14)
        ax1.set_xlabel('الجولة (Epoch)')
        ax1.set_ylabel('الدقة')
        ax1.legend()
        ax1.grid(True)
        
        # منحنى الخسارة
        ax2.plot(history.history['loss'], label='تدريب', color='blue')
        ax2.plot(history.history['val_loss'], label='اختبار', color='red')
        ax2.set_title('خسارة النموذج عبر الجولات', fontsize=14)
        ax2.set_xlabel('الجولة (Epoch)')
        ax2.set_ylabel('الخسارة')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(str(self.models_dir / "training_history.png"), dpi=150)
        plt.show()
        print("💾 تم حفظ الرسم البياني في models/training_history.png")
    
    def save_labels(self):
        """حفظ قاموس الحروف مع النموذج"""
        labels_str = {str(k): v for k, v in self.labels.items()}
        with open(self.models_dir / "labels.json", "w", encoding="utf-8") as f:
            json.dump(labels_str, f, ensure_ascii=False, indent=2)


# ======================================================
# تشغيل التدريب الكامل
# ======================================================
if __name__ == "__main__":
    trainer = ModelTrainer(
        data_dir="data/processed",
        models_dir="models"
    )
    
    # 1. تحميل البيانات
    X, y = trainer.load_data()
    
    # 2. تجهيز البيانات
    X_train, X_test, y_train, y_test = trainer.prepare_data(X, y)
    
    # 3. بناء النموذج
    num_classes = len(trainer.labels)
    model = trainer.build_model(
        input_shape=X_train.shape[1],  # 63
        num_classes=num_classes
    )
    
    # 4. تدريب النموذج
    history = trainer.train(X_train, X_test, y_train, y_test, epochs=150)
    
    # 5. تقييم النموذج
    trainer.evaluate(X_test, y_test)
    
    # 6. رسم منحنيات التدريب
    trainer.plot_training_history(history)
    
    # 7. حفظ قاموس الحروف
    trainer.save_labels()
    
    print("\n🎉 تم التدريب بنجاح!")
    print("الخطوة التالية: شغّل main.py لتجربة النظام في الوقت الفعلي")
