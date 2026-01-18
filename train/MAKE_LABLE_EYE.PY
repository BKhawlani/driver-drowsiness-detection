import os
import shutil
import random

# Dataset folders
eyes_open = r"D:\PROJE\data_sets\eye_dataSet_lable\opened"
eyes_closed =r"D:\PROJE\data_sets\eye_dataSet_lable\closed"
yawn_yes = r"D:\PROJE\data_sets\yawn_dataSet_label\yawn"
yawn_no = r"D:\PROJE\data_sets\yawn_dataSet_label\no_yawn"

# YOLO output folders
base = "YOLO_EYE"
train_img = f"{base}/images/train"
val_img = f"{base}/images/val"
train_lbl = f"{base}/labels/train"
val_lbl = f"{base}/labels/val"

for p in [train_img, val_img, train_lbl, val_lbl]:
    os.makedirs(p, exist_ok=True)

VAL = 0.2

def label_folder(folder, class_id):
    all_imgs = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png"))]

    for img in all_imgs:
        src = os.path.join(folder, img)
        
        if random.random() < VAL:
            dst_img = os.path.join(val_img, img)
            dst_lbl = os.path.join(val_lbl, img.replace(".jpg", ".txt").replace(".png", ".txt"))
        else:
            dst_img = os.path.join(train_img, img)
            dst_lbl = os.path.join(train_lbl, img.replace(".jpg", ".txt").replace(".png", ".txt"))

        shutil.copy(src, dst_img)

        with open(dst_lbl, "w") as f:
            f.write(f"{class_id} 0.5 0.5 1 1\n")

# Label Eyes
label_folder(eyes_open, 0)
label_folder(eyes_closed, 1)

print("Eye labeling complete!")
