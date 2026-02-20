"""Check IR image channel structure to determine if 4ch or 6ch fusion is appropriate."""
import cv2
import os
import numpy as np

ir_path = r'c:\Users\billmentz\MAIN\Postgrad\CV\final_project\Datasets\RGBT-Tiny_YOLO_rgb_ir\ir\train\images'

files = os.listdir(ir_path)[:5]  # Check first 5 images

print("IR Image Channel Analysis")
print("=" * 50)

for f in files:
    img = cv2.imread(os.path.join(ir_path, f))
    if img is None:
        print(f"{f}: Failed to load")
        continue

    ch0_eq_ch1 = np.allclose(img[:,:,0], img[:,:,1])
    ch1_eq_ch2 = np.allclose(img[:,:,1], img[:,:,2])
    all_equal = ch0_eq_ch1 and ch1_eq_ch2

    print(f"{f}:")
    print(f"  Shape: {img.shape}")
    print(f"  All channels identical: {all_equal}")
    if not all_equal:
        print(f"  Ch0==Ch1: {ch0_eq_ch1}, Ch1==Ch2: {ch1_eq_ch2}")
        print(f"  Mean per channel: B={img[:,:,0].mean():.1f}, G={img[:,:,1].mean():.1f}, R={img[:,:,2].mean():.1f}")

print("\n" + "=" * 50)
print("RECOMMENDATION:")
print("  If all channels identical -> Use 4-channel (RGB + IR grayscale)")
print("  If channels differ -> Consider 6-channel (RGB + IR color)")
