# ======================================================
# سكريبت التشغيل الكامل - run_pipeline.py
# شغّل هذا الملف لتنفيذ كل الخطوات بالترتيب
# ======================================================

import sys
import os
from pathlib import Path

def step1_verify_environment():
    """الخطوة 1: التحقق من البيئة"""
    print("\n" + "="*60)
    print("الخطوة 1: التحقق من المكتبات")
    print("="*60)
    
    errors = []
    
    try:
        import cv2
        print(f"  ✅ OpenCV: {cv2.__version__}")
    except ImportError:
        errors.append("opencv-python")
    
    try:
        import mediapipe as mp
        print(f"  ✅ MediaPipe: {mp.__version__}")
    except ImportError:
        errors.append("mediapipe")
    
    try:
        import tensorflow as tf
        print(f"  ✅ TensorFlow: {tf.__version__}")
    except ImportError:
        errors.append("tensorflow")
    
    try:
        import numpy as np
        print(f"  ✅ NumPy: {np.__version__}")
    except ImportError:
        errors.append("numpy")
    
    try:
        import sklearn
        print(f"  ✅ Scikit-learn: {sklearn.__version__}")
    except ImportError:
        errors.append("scikit-learn")
    
    if errors:
        print(f"\n❌ مكتبات مفقودة: {', '.join(errors)}")
        print(f"   شغّل: pip install {' '.join(errors)}")
        return False
    
    print("\n✅ جميع المكتبات متوفرة!")
    return True


def step2_check_dataset():
    """الخطوة 2: التحقق من وجود الداتاسيت"""
    print("\n" + "="*60)
    print("الخطوة 2: التحقق من الداتاسيت")
    print("="*60)
    
    data_dir = Path("data/raw")
    
    if not data_dir.exists():
        print(f"❌ مجلد الداتاسيت غير موجود: {data_dir}")
        print("\n📋 تعليمات:")
        print("  1. حمّل الداتاسيت من:")
        print("     https://www.kaggle.com/datasets/ammarsayedtaha/arabic-sign-language-dataset-2022")
        print("  2. فكّ الضغط")
        print("  3. ضع المجلدات في: data/raw/")
        print("  4. يجب أن يكون الهيكل:")
        print("     data/raw/")
        print("       أ/ (مجلد لكل حرف)")
        print("       ب/")
        print("       ت/")
        print("       ...")
        return False
    
    # فحص المحتوى
    class_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    
    if not class_dirs:
        print(f"❌ مجلد data/raw موجود لكنه فارغ!")
        return False
    
    total_images = 0
    for d in class_dirs:
        imgs = len(list(d.glob("*.jpg")) + list(d.glob("*.png")) + list(d.glob("*.jpeg")))
        total_images += imgs
    
    print(f"  ✅ عدد الحروف: {len(class_dirs)}")
    print(f"  ✅ إجمالي الصور: {total_images}")
    print(f"  ✅ الحروف: {[d.name for d in sorted(class_dirs)]}")
    
    return True


def step3_prepare_data():
    """الخطوة 3: تجهيز البيانات"""
    print("\n" + "="*60)
    print("الخطوة 3: تجهيز البيانات")
    print("="*60)
    
    # إذا البيانات جاهزة مسبقاً، تخطَّ هذه الخطوة
    if (Path("data/processed/X.npy").exists() and 
        Path("data/processed/y.npy").exists() and
        Path("data/processed/labels.json").exists()):
        
        import numpy as np
        X = np.load("data/processed/X.npy")
        print(f"  ✅ البيانات جاهزة مسبقاً ({len(X)} عينة)")
        
        response = input("  هل تريد إعادة التجهيز؟ (y/n): ").strip().lower()
        if response != 'y':
            return True
    
    from src.data_preparation import DataPreparator
    
    preparator = DataPreparator(
        data_dir="data/raw",
        output_dir="data/processed"
    )
    
    X, y, labels = preparator.prepare_dataset()
    
    return X is not None


def step4_train_model():
    """الخطوة 4: تدريب النموذج"""
    print("\n" + "="*60)
    print("الخطوة 4: تدريب النموذج")
    print("="*60)
    
    # إذا النموذج موجود مسبقاً، اسأل
    if Path("models/arabic_sign_model.h5").exists():
        print("  ✅ النموذج موجود مسبقاً")
        response = input("  هل تريد إعادة التدريب؟ (y/n): ").strip().lower()
        if response != 'y':
            return True
    
    from src.train_model import ModelTrainer
    
    trainer = ModelTrainer(
        data_dir="data/processed",
        models_dir="models"
    )
    
    X, y = trainer.load_data()
    X_train, X_test, y_train, y_test = trainer.prepare_data(X, y)
    
    num_classes = len(trainer.labels)
    trainer.build_model(input_shape=X_train.shape[1], num_classes=num_classes)
    
    history = trainer.train(X_train, X_test, y_train, y_test, epochs=150)
    
    accuracy, _ = trainer.evaluate(X_test, y_test)
    
    if accuracy < 0.70:
        print(f"\n⚠️  دقة النموذج منخفضة ({accuracy:.1%})")
        print("  نصائح لتحسين الدقة:")
        print("  - تأكد من أن الداتاسيت عالي الجودة")
        print("  - زد عدد epochs إلى 200")
        print("  - تأكد من أن الصور واضحة")
    
    trainer.plot_training_history(history)
    trainer.save_labels()
    
    return True


def step5_run_system():
    """الخطوة 5: تشغيل النظام"""
    print("\n" + "="*60)
    print("الخطوة 5: تشغيل النظام")
    print("="*60)
    
    # التحقق من وجود النموذج
    required_files = [
        "models/arabic_sign_model.h5",
        "models/labels.json",
        "models/norm_mean.npy",
        "models/norm_std.npy"
    ]
    
    missing = [f for f in required_files if not Path(f).exists()]
    
    if missing:
        print(f"❌ ملفات مفقودة: {missing}")
        print("شغّل خطوة التدريب أولاً")
        return False
    
    from main import ArabicSignLanguageSystem
    system = ArabicSignLanguageSystem()
    system.run()
    
    return True


# ======================================================
# القائمة الرئيسية
# ======================================================
if __name__ == "__main__":
    print("\n" + "🌟 "*20)
    print("نظام التعرف على لغة الإشارة العربية")
    print("Arabic Sign Language Recognition System")
    print("🌟 "*20)
    
    print("\nاختر ما تريد تشغيله:")
    print("  1. التحقق من البيئة فقط")
    print("  2. تجهيز البيانات فقط")
    print("  3. تدريب النموذج فقط")
    print("  4. تشغيل النظام (يتطلب نموذجاً مدرّباً)")
    print("  5. تشغيل كل الخطوات من البداية")
    
    choice = input("\nاختيارك (1-5): ").strip()
    
    if choice == "1":
        step1_verify_environment()
    
    elif choice == "2":
        if step1_verify_environment():
            if step2_check_dataset():
                step3_prepare_data()
    
    elif choice == "3":
        if step1_verify_environment():
            step4_train_model()
    
    elif choice == "4":
        step5_run_system()
    
    elif choice == "5":
        if not step1_verify_environment():
            sys.exit(1)
        if not step2_check_dataset():
            sys.exit(1)
        if not step3_prepare_data():
            sys.exit(1)
        if not step4_train_model():
            sys.exit(1)
        step5_run_system()
    
    else:
        print("اختيار غير صحيح!")
