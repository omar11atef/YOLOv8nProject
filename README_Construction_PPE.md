# Construction Site Safety Detection باستخدام YOLOv8

## 1. نبذة عن المشروع

المشروع بيستخدم نموذج **YOLOv8n** لاكتشاف الأشخاص ومعدات الوقاية الشخصية (PPE) وبعض مخالفات السلامة في مواقع البناء، اعتمادًا على Dataset اسمها **Construction-PPE** من Ultralytics.

الفكرة الأساسية:
1. تجهيز بيئة العمل في Google Colab.
2. تحميل نموذج YOLOv8n مُدرّب مسبقًا.
3. تنزيل Dataset وفهم تنظيمها وملفات الـ annotations.
4. عرض صورة من الداتا مع مربعات الـ Ground Truth.
5. تدريب النموذج على بيانات Construction-PPE.
6. تقييم النموذج وعرض الرسومات والنتائج.
7. مقارنة تجربتين تدريبيتين.
8. حفظ الأوزان والنتائج على Google Drive.

> **تنبيه مهم:** المشروع نموذج تجريبي/أكاديمي، ولا ينبغي الاعتماد عليه وحده لاتخاذ قرارات سلامة حقيقية في مواقع البناء. بعض الفئات، خصوصًا `no_goggle`، أظهر النموذج أداءً ضعيفًا فيها.

---

## 2. التقنيات والمكتبات

- **Python:** لغة تنفيذ المشروع.
- **Google Colab:** بيئة تشغيل الـ Notebook.
- **PyTorch:** إطار التعلم العميق الذي يعمل عليه YOLO.
- **Ultralytics YOLOv8:** تحميل النموذج والتدريب والتنبؤ والتقييم.
- **OpenCV (`cv2`):** قراءة الصور ورسم مربعات الاكتشاف.
- **Matplotlib:** عرض الصور والرسومات.
- **PyYAML (`yaml`):** قراءة وكتابة ملف إعدادات الداتا.
- **Google Drive:** حفظ ملفات المشروع والأوزان والنتائج.

النموذج المستخدم هو **YOLOv8n**؛ حرف `n` اختصار Nano، وهي نسخة صغيرة نسبيًا من YOLOv8.

---

## 3. بنية الـ Dataset

بعد تنزيل الداتا، الشكل الأساسي للمجلد:

```text
/content/datasets/construction-ppe/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

- `images/train`: صور التدريب، وعددها 800 صورة.
- `images/val`: صور التحقق، وعددها 200 صورة.
- `labels/train` و`labels/val`: ملفات annotation النصية المقابلة للصور.

كل سطر في ملف label بصيغة YOLO المعتادة:

```text
class_id x_center y_center width height
```

إحداثيات الصندوق (`x_center`, `y_center`, `width`, `height`) تكون normalized، أي قيم نسبية بين 0 و1 بالنسبة لأبعاد الصورة، وليست pixels.

### الفئات الاثنتا عشرة

| ID | اسم الفئة |
|---:|---|
| 0 | helmet |
| 1 | gloves |
| 2 | vest |
| 3 | boots |
| 4 | goggles |
| 5 | Person |
| 6 | no_helmet |
| 7 | no_goggle |
| 8 | no_gloves |
| 9 | no_boots |
| 10 | forklift |
| 11 | no_vest |

---

## 4. شرح خلايا الـ Notebook بالترتيب

### Cell 0 — تثبيت Ultralytics

```python
!pip install ultralytics
```

- علامة `!` معناها تنفيذ أمر من أوامر النظام داخل Colab.
- `pip install` بتثبت مكتبة Python.
- `ultralytics` هي المكتبة التي توفر واجهة YOLO لتحميل الموديل وتدريبه وتشغيله.

**ليه الخلية دي؟** لأن Colab قد لا تكون مكتبة Ultralytics مثبتة في الجلسة الحالية.

### Cell 1 — فحص البيئة ووجود GPU

```python
import torch
import ultralytics

print("PyTorch Version:", torch.__version__)
print("Ultralytics Version:", ultralytics.__version__)
print("GPU Available:", torch.cuda.is_available())
```

- `import torch`: استيراد PyTorch.
- `import ultralytics`: استيراد مكتبة Ultralytics.
- `torch.__version__`: عرض إصدار PyTorch.
- `ultralytics.__version__`: عرض إصدار Ultralytics.
- `torch.cuda.is_available()`: ترجع `True` لو CUDA/GPU متاح للاستخدام.

**ليه الخلية دي؟** للتأكد من إصدارات المكتبات وأن بيئة Colab شايفة كارت الشاشة.

### Cell 2 — تحميل YOLOv8n pretrained

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

print("YOLOv8n Loaded Successfully!")
```

- `from ultralytics import YOLO`: استيراد كلاس YOLO.
- `YOLO("yolov8n.pt")`: تحميل أوزان YOLOv8n المدربة مسبقًا.
- لو الملف غير موجود محليًا، Ultralytics بتنزل الأوزان تلقائيًا.

**يعني إيه pretrained؟** الموديل اتعلم قبل كده من بيانات عامة، ونقدر نستخدم الأوزان دي كنقطة بداية بدل ما نبدأ التدريب من الصفر.

### Cell 3 — تجربة النموذج الأصلي على صورة

```python
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    conf=0.25,
    save=True
)

print("Detection Completed!")
```

- `model.predict(...)`: تشغيل عملية التنبؤ واكتشاف الأجسام.
- `source`: الصورة أو الفيديو أو المجلد المراد تحليله. هنا رابط صورة bus.
- `conf=0.25`: عرض الاكتشافات التي درجة الثقة فيها 25% أو أكثر.
- `save=True`: حفظ الصورة الناتجة بعد رسم مربعات الاكتشاف.

**ملاحظة:** صورة الحافلة دي مجرد اختبار للتأكد أن YOLO يعمل؛ ليست صورة من مشروع البناء ولا تدخل في تدريب Construction-PPE.

### Cell 4 — تنزيل Construction-PPE

```python
from ultralytics.utils.downloads import download

dataset_url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"

download(
    dataset_url,
    dir="/content/datasets",
    unzip=True
)

print("Construction PPE Dataset Downloaded!")
```

- `download`: أداة تنزيل من Ultralytics.
- `dataset_url`: رابط ملف الداتا المضغوط.
- `dir`: مكان حفظ الداتا.
- `unzip=True`: فك ضغط الملف بعد تنزيله.

**النتيجة:** إنشاء مجلد الداتا داخل `/content/datasets`.

### Cell 5 — التأكد من وجود الداتا واستكشاف المجلدات

```python
import os

dataset_path = "/content/datasets/construction-ppe"

print("Dataset exists:", os.path.exists(dataset_path))

for root, dirs, files in os.walk(dataset_path):
    level = root.replace(dataset_path, "").count(os.sep)

    if level <= 2:
        print("  " * level + os.path.basename(root) + "/")
```

- `os`: مكتبة للتعامل مع الملفات والمجلدات.
- `os.path.exists`: تتأكد هل المسار موجود.
- `os.walk`: تمر على المجلدات والملفات بشكل متكرر.
- `level`: حساب عمق المجلد بالنسبة للمجلد الرئيسي.
- `if level <= 2`: عرض المستويات الأولى فقط حتى لا تكون القائمة طويلة.
- `os.path.basename`: استخراج اسم المجلد فقط.

### Cell 6 — البحث عن ملفات YAML

```python
import glob
import os

yaml_files = glob.glob(
    "/content/datasets/construction-ppe/**/*.yaml",
    recursive=True
)

print("YAML Files:", yaml_files)
```

- `glob`: البحث عن الملفات باستخدام نمط مسار.
- `**/*.yaml`: البحث عن ملفات YAML داخل المجلدات الفرعية أيضًا.
- `recursive=True`: تفعيل البحث المتكرر داخل كل المجلدات.

ملف YAML يحتوي إعدادات الداتا، مثل أسماء الفئات ومسارات الصور.

### Cell 7 — قراءة إعدادات الداتا

```python
import yaml

yaml_path = yaml_files[0]

with open(yaml_path, "r") as file:
    data = yaml.safe_load(file)

print("Dataset Configuration:")
print(data)
```

- `yaml`: مكتبة التعامل مع ملفات YAML.
- `yaml_files[0]`: اختيار أول ملف YAML تم العثور عليه.
- `open(..., "r")`: فتح الملف للقراءة.
- `yaml.safe_load`: تحويل محتوى YAML إلى قاموس Python.
- `data`: متغير يحمل إعدادات الداتا، ومنها أسماء الفئات.

### Cell 8 — حساب عدد صور التدريب والتحقق

```python
train_images = glob.glob(
    "/content/datasets/construction-ppe/images/train/*"
)

val_images = glob.glob(
    "/content/datasets/construction-ppe/images/val/*"
)

print("Training Images:", len(train_images))
print("Validation Images:", len(val_images))
```

- `glob.glob`: تجميع مسارات الصور داخل كل مجلد.
- `train_images`: قائمة صور التدريب.
- `val_images`: قائمة صور التحقق.
- `len(...)`: حساب عدد العناصر في كل قائمة.

النتيجة في المشروع: 800 صورة تدريب و200 صورة Validation.

### Cell 9 — استيراد أدوات فحص الصور

```python
import cv2
import matplotlib.pyplot as plt
import os
import random
```

- `cv2`: OpenCV لقراءة الصور والرسم عليها.
- `matplotlib.pyplot`: عرض الصور.
- `os`: التعامل مع أسماء ومسارات الملفات.
- `random`: اختيار صورة عشوائية.

### Cell 10 — اختيار صورة تدريب عشوائية

```python
image_path = random.choice(train_images)

print("Selected Image:", image_path)
```

- `random.choice`: اختيار عنصر عشوائي من القائمة.
- `image_path`: مسار الصورة المختارة.

**الهدف:** فحص مثال من الداتا بدل الاعتماد على أسماء صور ثابتة.

### Cell 11 — تحديد ملف الـ Label المقابل للصورة

```python
image_name = os.path.splitext(
    os.path.basename(image_path)
)[0]

label_path = os.path.join(
    "/content/datasets/construction-ppe/labels/train",
    image_name + ".txt"
)

print("Label File:", label_path)
```

- `os.path.basename`: استخراج اسم الصورة من المسار.
- `os.path.splitext`: فصل اسم الملف عن الامتداد.
- `[0]`: أخذ الاسم بدون الامتداد.
- `os.path.join`: تكوين مسار ملف الـ label.
- `image_name + ".txt"`: لأن ملف annotation يحمل نفس اسم الصورة لكن بامتداد txt.

### Cell 12 — قراءة الصورة ومعرفة أبعادها

```python
img = cv2.imread(image_path)

img = cv2.cvtColor(
    img,
    cv2.COLOR_BGR2RGB
)

height, width, _ = img.shape

print("Image Width:", width)
print("Image Height:", height)
```

- `cv2.imread`: قراءة الصورة.
- OpenCV يقرأ الصورة بترتيب قنوات BGR؛ لذلك `cv2.cvtColor` يحولها إلى RGB حتى تظهر ألوانها بشكل صحيح مع Matplotlib.
- `img.shape`: يعطينا الأبعاد بالترتيب (height, width, channels).
- `_`: عدد قنوات اللون، ولا نحتاج استخدامه هنا.

### Cell 13 — رسم الـ Ground Truth Bounding Boxes

```python
with open(label_path, "r") as f:
    lines = f.readlines()

for line in lines:

    class_id, x, y, w, h = map(
        float,
        line.split()
    )

    x1 = int((x - w/2) * width)
    y1 = int((y - h/2) * height)

    x2 = int((x + w/2) * width)
    y2 = int((y + h/2) * height)

    class_name = data["names"][int(class_id)]

    cv2.rectangle(
        img,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.putText(
        img,
        class_name,
        (x1, max(y1 - 5, 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 0, 0),
        2
    )
```

شرح التنفيذ:

1. فتح ملف الـ label وقراءة كل سطر.
2. `line.split()` تقسّم السطر إلى خمسة أرقام.
3. `map(float, ...)` تحول الأرقام إلى نوع عشري.
4. `class_id` هو رقم الفئة، و`x, y` مركز الصندوق، و`w, h` عرضه وارتفاعه النسبيان.
5. تحويل إحداثيات YOLO النسبية إلى pixels:
   - `x1`, `y1`: الركن العلوي الأيسر.
   - `x2`, `y2`: الركن السفلي الأيمن.
6. `data["names"][int(class_id)]`: تحويل رقم الفئة إلى اسمها.
7. `cv2.rectangle`: رسم مستطيل أخضر حول الجسم.
8. `cv2.putText`: كتابة اسم الفئة بجوار المستطيل.
9. `max(y1 - 5, 15)`: منع وضع النص خارج أعلى الصورة قدر الإمكان.

هذه المربعات هي **Ground Truth**، أي annotations الصحيحة الموجودة في الداتا، وليست توقعات النموذج.

### Cells 14 إلى 19 — أجزاء منفصلة من كود الرسم

الخلايا دي بتعيد عرض أجزاء من المنطق الموجود كاملًا في Cell 13:

- **Cell 14:** فتح ملف الـ label وقراءة الأسطر.
- **Cell 15:** تقسيم السطر إلى `class_id, x, y, w, h`.
- **Cell 16:** تحويل الإحداثيات النسبية إلى إحداثيات pixels.
- **Cell 17:** استخراج اسم الفئة من رقمها.
- **Cell 18:** رسم المستطيل.
- **Cell 19:** كتابة اسم الفئة على الصورة.

هي خلايا تعليمية/مجزأة لتوضيح خطوات الرسم. مش مطلوب تشغيلها منفصلة بعد Cell 13؛ لأن Cell 13 يحتوي بالفعل على الكود كاملًا. وبعضها يعتمد على متغير `line` أو متغيرات تم إنشاؤها في الخلايا السابقة.

### Cell 20 — عرض الصورة بعد إضافة الـ annotations

```python
plt.figure(figsize=(12, 8))

plt.imshow(img)

plt.axis("off")

plt.title("Construction PPE - Dataset Annotation")

plt.show()
```

- `plt.figure(figsize=(12, 8))`: تحديد حجم مساحة العرض.
- `plt.imshow(img)`: عرض الصورة.
- `plt.axis("off")`: إخفاء المحاور والأرقام.
- `plt.title`: إضافة عنوان.
- `plt.show`: إظهار النتيجة.

### Cell 21 — إنشاء ملف YAML مخصص للتدريب

```python
import yaml

dataset_config = {
    "path": "/content/datasets/construction-ppe",
    "train": "images/train",
    "val": "images/val",
    "names": data["names"]
}

new_yaml_path = "/content/datasets/construction-ppe/data.yaml"

with open(new_yaml_path, "w") as file:
    yaml.dump(dataset_config, file, sort_keys=False)

print("YAML file created successfully!")
print(new_yaml_path)
```

القاموس `dataset_config` يحدد:
- `path`: المجلد الرئيسي للداتا.
- `train`: مسار صور التدريب نسبةً للمجلد الرئيسي.
- `val`: مسار صور التحقق.
- `names`: أسماء الفئات.

ثم يتم حفظ القاموس في ملف `data.yaml` باستخدام `yaml.dump`.

`sort_keys=False` يحافظ على ترتيب المفاتيح كما كتبناها.

### Cell 22 — التحقق من أن إعدادات الداتا سليمة

```python
from ultralytics.data.utils import check_det_dataset

checked_data = check_det_dataset(new_yaml_path)

print("Dataset loaded successfully!")
print("Number of Classes:", checked_data["nc"])
print("Class Names:", checked_data["names"])
print("Training Path:", checked_data["train"])
print("Validation Path:", checked_data["val"])
```

- `check_det_dataset`: أداة Ultralytics لفحص إعدادات Detection Dataset.
- `new_yaml_path`: ملف الإعدادات الذي أنشأناه.
- `checked_data`: الإعدادات بعد قراءتها والتحقق منها.
- `nc`: عدد الفئات.
- `names`: أسماء الفئات.
- `train` و`val`: المسارات النهائية التي سيستخدمها التدريب.

**الهدف:** اكتشاف أخطاء المسارات أو إعدادات الفئات قبل بدء التدريب.

### Cell 23 — تجهيز موديل التدريب الأول

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

print("Model is ready for training!")
```

تحميل YOLOv8n من الأوزان pretrained مرة أخرى ليكون نقطة البداية لتدريب Construction-PPE.

### Cell 24 — تدريب التجربة الأولى (10 Epochs)

```python
results = model.train(
    data=new_yaml_path,
    epochs=10,
    imgsz=640,
    batch=8,
    device=0,
    project="/content/runs",
    name="construction_ppe"
)
```

شرح أهم الـ hyperparameters:

- `data`: ملف إعدادات الداتا.
- `epochs=10`: المرور على بيانات التدريب 10 مرات.
- `imgsz=640`: تغيير/تجهيز الصور لحجم 640×640 أثناء التدريب.
- `batch=8`: معالجة 8 صور في الدفعة الواحدة.
- `device=0`: استخدام أول GPU متاح، وهو Tesla T4 في جلسة المشروع.
- `project`: المجلد الرئيسي لحفظ نتائج التدريب.
- `name`: اسم مجلد التجربة.

الموديل بيتعلم تعديل أوزانه لتقليل أخطاء التوقع، وUltralytics بتنفذ التدريب والتحقق الدوري وتحفظ أفضل checkpoint باسم `best.pt` وآخر checkpoint باسم `last.pt`.

### Cell 25 — عرض رسومات التدريب والتقييم

```python
import os
import matplotlib.pyplot as plt
from IPython.display import display, Image

results_dir = "/content/runs/construction_ppe"

files_to_show = [
    "results.png",
    "confusion_matrix.png",
    "PR_curve.png"
]

for filename in files_to_show:
    filepath = os.path.join(results_dir, filename)

    if os.path.exists(filepath):
        print(filename)
        display(Image(filename=filepath))
    else:
        print(filename, "not found")
```

- `results_dir`: مجلد نتائج التدريب.
- `files_to_show`: أسماء الرسومات المطلوب عرضها.
- `os.path.join`: تكوين المسار الكامل لكل صورة.
- `os.path.exists`: التأكد من أن الملف موجود.
- `display(Image(...))`: عرض الصورة داخل Notebook.

معاني الرسومات:
- `results.png`: تطور خسائر التدريب ومقاييس الأداء عبر الـ epochs.
- `confusion_matrix.png`: يوضح الفئات الصحيحة والتداخل بين الفئات التي يخلط النموذج بينها.
- `PR_curve.png`: يوضح العلاقة بين Precision وRecall عند مستويات ثقة مختلفة.

### Cell 26 — تجربة أفضل موديل على صورة Validation

```python
from ultralytics import YOLO
from IPython.display import display, Image
import glob
import os

# تحميل أفضل موديل بعد التدريب
best_model = YOLO(
    "/content/runs/construction_ppe/weights/best.pt"
)

# اختيار صورة من صور التحقق
image_path = glob.glob(
    "/content/datasets/construction-ppe/images/val/*"
)[0]

print("Testing image:", image_path)

# تشغيل التوقع
results = best_model.predict(
    source=image_path,
    conf=0.25,
    save=True
)

# عرض الصورة بعد الاكتشاف
output_path = results[0].save_dir
saved_image = os.path.join(output_path, os.path.basename(image_path))

display(Image(filename=saved_image))
```

- `best_model`: تحميل أفضل checkpoint حسب نتائج التدريب.
- `glob.glob(...)[0]`: اختيار أول صورة في مجلد Validation.
- `predict`: تشغيل اكتشاف الأجسام.
- `conf=0.25`: حد الثقة الأدنى.
- `save=True`: حفظ الصورة الناتجة.
- `results[0]`: نتيجة الصورة الأولى.
- `save_dir`: مجلد حفظ المخرجات.
- `os.path.basename`: استخراج اسم الصورة لاستخدامه في مسار الناتج.
- `display(Image(...))`: عرض الصورة بعد رسم التوقعات.

**الفرق بين Cell 13 وCell 26:** الأولى تعرض الـ Ground Truth الموجودة في الـ labels، أما الثانية تعرض توقعات الموديل.

### Cell 27 — ربط Google Drive

```python
from google.colab import drive

drive.mount('/content/drive')
```

- استيراد أداة Google Drive الخاصة بـ Colab.
- `drive.mount`: ربط Google Drive بمجلد `/content/drive` بعد الموافقة على الصلاحيات.

### Cell 28 — حفظ نتائج التجربة الأولى وملف YAML على Drive

```python
import shutil
import os

backup_path = "/content/drive/MyDrive/Construction_PPE_Project"

os.makedirs(backup_path, exist_ok=True)

shutil.copytree(
    "/content/runs/construction_ppe",
    os.path.join(backup_path, "training_results"),
    dirs_exist_ok=True
)

shutil.copy(
    "/content/datasets/construction-ppe/data.yaml",
    os.path.join(backup_path, "data.yaml")
)

print("Project backup completed successfully!")
print("Saved at:", backup_path)
```

- `shutil`: أدوات نسخ الملفات والمجلدات.
- `backup_path`: مجلد المشروع على Google Drive.
- `os.makedirs(..., exist_ok=True)`: إنشاء المجلد إذا لم يكن موجودًا، بدون خطأ إذا كان موجودًا.
- `copytree`: نسخ مجلد نتائج التدريب كاملًا، بما فيه الأوزان والرسومات.
- `dirs_exist_ok=True`: السماح بالنسخ داخل مجلد موجود.
- `shutil.copy`: نسخ ملف YAML.

### Cell 29 — عرض الملفات التي تم حفظها

```python
import os

for root, dirs, files in os.walk(backup_path):
    for file in files:
        print(os.path.join(root, file))
```

الخلية بتمر على كل المجلدات والملفات داخل مجلد المشروع على Drive وتطبع المسار الكامل لكل ملف، للتأكد من النسخ.

### Cell 30 — تحميل أفضل موديل من Drive في جلسة جديدة

```python
from google.colab import drive
drive.mount('/content/drive')

from ultralytics import YOLO

best_model = YOLO(
    "/content/drive/MyDrive/Construction_PPE_Project/training_results/weights/best.pt"
)

print("Best model loaded successfully!")
```

دي خلية استعادة الموديل بعد انتهاء جلسة Colab:
- ربط Drive مرة أخرى.
- تحميل YOLO.
- فتح `best.pt` من المسار المحفوظ.

### Cell 31 — إعادة تقييم أفضل موديل

```python
metrics = best_model.val(
    data="/content/drive/MyDrive/Construction_PPE_Project/data.yaml",
    split="val",
    imgsz=640,
    batch=8,
    device=0
)

print("Evaluation completed!")
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
```

- `best_model.val`: تقييم الموديل على بيانات Validation؛ لا يعيد التدريب.
- `data`: ملف إعدادات الداتا.
- `split="val"`: استخدام مجموعة Validation.
- `imgsz=640`: حجم الصور.
- `batch=8`: حجم الدفعة أثناء التقييم.
- `device=0`: استخدام GPU.

المقاييس:
- **Precision:** من كل الاكتشافات التي أعلنها الموديل، ما نسبة الاكتشافات الصحيحة؟
- **Recall:** من كل الأجسام الحقيقية الموجودة، ما نسبة التي اكتشفها الموديل؟
- **mAP50:** متوسط AP للفئات عند IoU يساوي 0.50.
- **mAP50-95:** متوسط AP عبر عتبات IoU من 0.50 إلى 0.95، وهو معيار أكثر صرامة.

### Cell 32 — حفظ نتائج التقييم على Drive

```python
import shutil
import os

source = "/content/runs/detect/val-2"

destination = (
    "/content/drive/MyDrive/"
    "Construction_PPE_Project/evaluation_results"
)

shutil.copytree(
    source,
    destination,
    dirs_exist_ok=True
)

print("Evaluation results saved to Google Drive!")
```

- `source`: مجلد مخرجات عملية التقييم في جلسة Colab الحالية.
- `destination`: مجلد حفظ التقييم على Drive.
- `copytree`: نسخ الرسومات والملفات الناتجة.

**ملاحظة:** اسم مجلد التقييم مثل `val-2` ممكن يتغير حسب عدد مرات تشغيل التقييم. لو أعدت تشغيل الخلية في جلسة أخرى، راجع المسار الفعلي الذي طبعه Ultralytics بدل افتراض أن الاسم ما زال `val-2`.

### Cell 33 — تحميل نموذج البداية للتجربة الثانية

```python
from ultralytics import YOLO

model_exp2 = YOLO("yolov8n.pt")

print("Experiment 2 model loaded successfully!")
```

تحميل نفس النموذج الأصلي pretrained من جديد، بدل تحميل `best.pt` الخاص بالتجربة الأولى. الهدف أن تبدأ التجربة الثانية من نقطة البداية نفسها.

### Cell 34 — التجربة الثانية (15 Epochs)

```python
results_exp2 = model_exp2.train(
    data="/content/drive/MyDrive/Construction_PPE_Project/data.yaml",
    epochs=15,
    imgsz=640,
    batch=8,
    device=0,
    project="/content/runs",
    name="construction_ppe_exp2"
)
```

الإعدادات مثل التجربة الأولى، باستثناء عدد الـ epochs واسم مجلد النتائج:
- `epochs=15`: تدريب لمدة 15 epoch.
- `name="construction_ppe_exp2"`: حفظ التجربة في مجلد مستقل.

**مهم للتوثيق:** سجل التدريب يؤكد أن التجربة الثانية نفذت 15 Epochs، وليس 20.

### Cell 35 — حفظ أوزان التجربة الثانية

```python
import os
import shutil

source = "/content/runs/construction_ppe_exp2/weights"
destination = "/content/drive/MyDrive/Construction_PPE_Project/experiment_2_weights"

os.makedirs(destination, exist_ok=True)

shutil.copytree(
    source,
    destination,
    dirs_exist_ok=True
)

print("Experiment 2 models saved successfully!")
```

- `source`: مجلد أوزان التجربة الثانية.
- `destination`: مجلد منفصل على Drive.
- `os.makedirs`: إنشاء مجلد الحفظ.
- `copytree`: نسخ `best.pt` و`last.pt` وأي ملفات أوزان أخرى موجودة.

### Cell 36 — التأكد من حفظ كل ملفات الموديل

```python
import os

project_path = "/content/drive/MyDrive/Construction_PPE_Project"

for root, dirs, files in os.walk(project_path):
    for file in files:
        if file.endswith(".pt"):
            print(os.path.join(root, file))
```

- المرور على مجلد المشروع على Drive.
- `file.endswith(".pt")`: إظهار ملفات أوزان PyTorch فقط.
- طباعة المسار الكامل لكل وزن محفوظ.

المتوقع وجود:
- `training_results/weights/best.pt`
- `training_results/weights/last.pt`
- `experiment_2_weights/best.pt`
- `experiment_2_weights/last.pt`

### Cell 37 — خلية فارغة

الخلية الأخيرة فارغة ولا تنفذ أي عملية.

---

## 5. نتائج المشروع

### التجربة الأولى

تم تدريب YOLOv8n لمدة 10 Epochs على Construction-PPE، وكانت نتائج التقييم:

| المقياس | النتيجة |
|---|---:|
| Precision | 83.25% |
| Recall | 65.50% |
| mAP50 | 71.79% |
| mAP50-95 | 49.98% |

### التجربة الثانية

تم تدريب YOLOv8n من الأوزان الأصلية pretrained لمدة 15 Epochs، وكانت أفضل نتائج Validation:

| المقياس | النتيجة |
|---|---:|
| Precision | 84.90% |
| Recall | 65.90% |
| mAP50 | 73.40% |
| mAP50-95 | 51.20% |

### مقارنة التجربتين

| المقياس | 10 Epochs | 15 Epochs |
|---|---:|---:|
| Precision | 83.25% | 84.90% |
| Recall | 65.50% | 65.90% |
| mAP50 | 71.79% | 73.40% |
| mAP50-95 | 49.98% | 51.20% |

التجربة الثانية حققت تحسنًا بسيطًا في المقاييس الأربعة. هذا يشير إلى أن زيادة التدريب من 10 إلى 15 Epochs حسّنت الأداء على مجموعة Validation المستخدمة.

### ملاحظة عن الفئات

فئة `no_goggle` كان أداؤها ضعيفًا في التجربتين. في تقييم التجربة الثانية كان Recall حوالي 5.93% وmAP50 حوالي 20.9%. لذلك لا يصح وصف النموذج بأنه يكتشف كل مخالفات السلامة بكفاءة متساوية.

### ملاحظة علمية عن المقارنة

- مقارنة Epoch 1 بأفضل Epoch في التجربة الثانية توضح تطور الأداء أثناء التدريب.
- مقارنة التجربة الأولى والثانية هي مقارنة بين أفضل نتائج موديلين تم تدريبهما من أوزان YOLOv8n الأصلية على نفس الداتا، لكن بعدد Epochs مختلف.
- لا توجد في الـ Notebook نتيجة تقييم موثقة للموديل الأصلي على Construction-PPE قبل أي Fine-tuning؛ لذلك لا ينبغي تقديم أرقام Epoch 1 باعتبارها تقييمًا للموديل الأصلي قبل التدريب.

---

## 6. أين توجد الملفات المحفوظة؟

المجلد الرئيسي على Google Drive:

```text
MyDrive/
└── Construction_PPE_Project/
    ├── data.yaml
    ├── training_results/
    │   ├── weights/
    │   │   ├── best.pt
    │   │   └── last.pt
    │   ├── results.png
    │   ├── confusion_matrix.png
    │   ├── PR_curve.png
    │   └── results.csv
    ├── evaluation_results/
    │   └── (ملفات ورسومات التقييم)
    └── experiment_2_weights/
        ├── best.pt
        └── last.pt
```

قد تحتوي مجلدات النتائج على ملفات إضافية مثل منحنيات Precision وRecall وصور التدريب والتحقق.

### الفرق بين ملفات الأوزان

- `best.pt`: الأوزان التي حققت أفضل نتيجة وفق معيار التحقق الذي يستخدمه Ultralytics أثناء التدريب.
- `last.pt`: الأوزان في آخر Epoch من التدريب.

احتفظ بالملفين، لكن عند تشغيل أفضل نموذج للمشروع غالبًا استخدم `best.pt`.

---

## 7. تشغيل المشروع مرة أخرى في جلسة Colab جديدة

### الخطوة 1: تثبيت المكتبة وربط Drive

```python
!pip install ultralytics

from google.colab import drive
drive.mount('/content/drive')
```

### الخطوة 2: استعادة Dataset

مجلد `/content` مؤقت، وقد يتم مسحه بعد انتهاء جلسة Colab. في المشروع تم حفظ ملف `data.yaml` والأوزان والنتائج على Drive، لكن صور وملفات labels الخاصة بالداتا لم يتم نسخها إلى Drive ضمن النسخة الاحتياطية المذكورة.

لذلك يلزم تنزيل الداتا مرة أخرى عند الحاجة:

```python
from ultralytics.utils.downloads import download

dataset_url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"

download(
    dataset_url,
    dir="/content/datasets",
    unzip=True
)
```

### الخطوة 3: تحميل أفضل موديل

```python
from ultralytics import YOLO

best_model = YOLO(
    "/content/drive/MyDrive/Construction_PPE_Project/training_results/weights/best.pt"
)
```

### الخطوة 4: تشغيل التنبؤ على صورة جديدة

```python
results = best_model.predict(
    source="/content/path_to_your_image.jpg",
    conf=0.25,
    save=True
)
```

غيّر `source` إلى المسار الفعلي للصورة التي تريد اختبارها.

### الخطوة 5: تقييم الموديل

بعد استعادة الداتا والتأكد من أن مسارات ملف YAML صحيحة:

```python
metrics = best_model.val(
    data="/content/drive/MyDrive/Construction_PPE_Project/data.yaml",
    split="val",
    imgsz=640,
    batch=8,
    device=0
)
```

**مهم:** ملف `data.yaml` المحفوظ يحتوي مسارًا محليًا يبدأ بـ `/content/datasets/...`. إذا تغير مكان الداتا، يجب تعديل `path` في YAML إلى المسار الحالي الصحيح قبل التقييم أو التدريب.

---

## 8. الخلاصة

تم بناء Pipeline لاكتشاف معدات الوقاية الشخصية ومخالفات السلامة في مواقع البناء باستخدام YOLOv8n. شمل العمل تجهيز البيانات، فحص الـ annotations، تدريب النموذج في تجربتين، تقييم النتائج، عرض الرسومات، وتجربة التنبؤ على صورة من مجموعة Validation.

حققت التجربة الثانية (15 Epochs) أفضل نتيجة إجمالية بين التجربتين المسجلتين، حيث وصلت إلى mAP50 قدره 73.40% وmAP50-95 قدره 51.20%. ومع ذلك، ما زالت بعض الفئات مثل `no_goggle` تمثل تحديًا يحتاج إلى تحسين.

**هذا المشروع نموذج أكاديمي للتجربة والتقييم، وليس نظامًا معتمدًا لاتخاذ قرارات السلامة في مواقع العمل.**
