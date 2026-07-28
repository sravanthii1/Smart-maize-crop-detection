import os
from PIL import Image
import glob

data_dir = 'data'
classes = ['Blight', 'Common_Rust', 'Gray_Leaf_Spot', 'Healthy']
total_images = 0
corrupted = []

for cls in classes:
    folder = os.path.join(data_dir, cls)
    images = glob.glob(os.path.join(folder, '*'))
    print(f"{cls}: {len(images)} images")
    total_images += len(images)
    for img_path in images:
        try:
            img = Image.open(img_path)
            img.verify()  # Check if image is corrupted
        except Exception as e:
            corrupted.append((img_path, str(e)))

print(f"Total images: {total_images}")
if corrupted:
    print("Corrupted images:")
    for path, err in corrupted:
        print(f"  {path}: {err}")
else:
    print("All images verified successfully!")