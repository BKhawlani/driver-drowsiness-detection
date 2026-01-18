import os
import shutil
import random

datasets = {
    "yawn": r"D:/PROJE/data_sets/yawn_dataSet_label/yawn",
    "no_yawn": r"D:/PROJE/data_sets/yawn_dataSet_label/no_yawn"
}

class_ids = {
    "yawn": 0,
    "no_yawn": 1
}

base = "Yawn_Model_Dataset"
images_train = os.path.join(base, "images/train")
images_val = os.path.join(base, "images/val")
labels_train = os.path.join(base, "labels/train")
labels_val = os.path.join(base, "labels/val")

for path in [images_train, images_val, labels_train, labels_val]:
    os.makedirs(path, exist_ok=True)

VAL_SPLIT = 0.2

for cls, folder in datasets.items():
    class_id = class_ids[cls] # etiketler
    all_imgs = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    for img in all_imgs:
        img_path = os.path.join(folder, img)

        if random.random() < VAL_SPLIT:
            dst_img = os.path.join(images_val, img)
            dst_label = os.path.join(labels_val, img.replace(".jpg", ".txt").replace(".png", ".txt"))
        else:
            dst_img = os.path.join(images_train, img)
            dst_label = os.path.join(labels_train, img.replace(".jpg", ".txt").replace(".png", ".txt"))

        shutil.copy(img_path, dst_img)

        with open(dst_label, "w") as f:
            f.write(f"{class_id} 0.5 0.5 1 1\n")

print("Yawn dataset ready!")
