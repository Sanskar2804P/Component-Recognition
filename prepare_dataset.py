import os
import shutil
import random

# Original dataset
SOURCE = r"C:\Users\Sanskar Pathak\OneDrive\Documents\MLProject\files\dataset"

# New dataset
OUTPUT = r"C:\Users\Sanskar Pathak\OneDrive\Documents\MLProject\files\resistor_dataset"

# Validation percentage
VAL_RATIO = 0.20

# Reproducible split
random.seed(42)

# Image extensions
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

# Create train and validation folders
train_dir = os.path.join(OUTPUT, "train")
val_dir = os.path.join(OUTPUT, "val")

os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

# Get resistor class folders
classes = [
    folder for folder in os.listdir(SOURCE)
    if os.path.isdir(os.path.join(SOURCE, folder))
]

print(f"Found {len(classes)} resistor classes.")

for class_name in classes:

    source_class = os.path.join(SOURCE, class_name)

    images = [
        file for file in os.listdir(source_class)
        if file.lower().endswith(IMAGE_EXTENSIONS)
    ]

    if len(images) == 0:
        print(f"Skipping empty folder: {class_name}")
        continue

    random.shuffle(images)

    split_index = int(len(images) * (1 - VAL_RATIO))

    train_images = images[:split_index]
    val_images = images[split_index:]

    train_class = os.path.join(train_dir, class_name)
    val_class = os.path.join(val_dir, class_name)

    os.makedirs(train_class, exist_ok=True)
    os.makedirs(val_class, exist_ok=True)

    for image in train_images:
        shutil.copy2(
            os.path.join(source_class, image),
            os.path.join(train_class, image)
        )

    for image in val_images:
        shutil.copy2(
            os.path.join(source_class, image),
            os.path.join(val_class, image)
        )

    print(
        f"{class_name}: "
        f"{len(train_images)} train, "
        f"{len(val_images)} validation"
    )

print("\nDataset preparation complete!")
print(f"Training data:   {train_dir}")
print(f"Validation data: {val_dir}")