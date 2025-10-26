import cv2
import numpy as np
from pathlib import Path
from rembg import remove
from PIL import Image

def remove_background_from_image(img_path: Path, output_path: Path):
    """Remove background from a single image and save the result."""
    try:
        # Load image using OpenCV
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"⚠️  Skipping invalid image: {img_path}")
            return

        # Convert to PIL for rembg
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        # Remove background
        result = remove(pil_img)

        # Convert result back to OpenCV BGRA (to keep transparency)
        result_np = np.array(result)
        if result_np.shape[2] == 3:
            result_np = cv2.cvtColor(result_np, cv2.COLOR_RGB2BGRA)
        else:
            result_np = cv2.cvtColor(result_np, cv2.COLOR_RGBA2BGRA)

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Save image with transparency
        cv2.imwrite(str(output_path), result_np)
        print(f"✅ Background removed: {output_path}")

    except Exception as e:
        print(f"❌ Error processing {img_path}: {e}")

def process_valid_folder(input_dir='hats/valid', output_dir='hats_bg_removed'):
    """Process all images from hats/valid and save them to a new folder."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    if not input_path.exists():
        print(f"⚠️  Input folder not found: {input_path}")
        return

    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']

    # Loop through all subfolders (e.g., categories)
    for class_folder in input_path.glob('*'):
        if class_folder.is_dir():
            for ext in image_extensions:
                for img_file in class_folder.glob(ext):
                    relative_path = img_file.relative_to(input_path)
                    save_path = output_path / relative_path.with_suffix('.png')
                    remove_background_from_image(img_file, save_path)
        else:
            # Handle case where images are directly in hats/valid/
            for ext in image_extensions:
                for img_file in input_path.glob(ext):
                    save_path = output_path / img_file.name
                    remove_background_from_image(img_file, save_path)

if __name__ == "__main__":
    print("🎩 Removing backgrounds from 'hats/valid' ...")
    process_valid_folder()
    print("✅ Done! Processed images saved in 'hats_valid_removed/'")
