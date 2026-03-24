import os
import argparse
import numpy as np
import cv2

def load_and_normalize_sar(image_path, clip_percentile=99.0):
    """
    Load a raw SAR .tiff image, normalize and scale to 8-bit.
    Requires rasterio or tifffile. We attempt to use tifffile or cv2.
    """
    try:
        import rasterio
        with rasterio.open(image_path) as src:
            img = src.read(1) # Read the first band (e.g., VV)
    except ImportError:
        try:
            import tifffile
            img = tifffile.imread(image_path)
            if len(img.shape) > 2:
                img = img[:, :, 0] # take first channel
        except ImportError:
            # Fallback to cv2
            print("Warning: rasterio/tifffile not installed. Falling back to OpenCV.")
            img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
            if len(img.shape) > 2:
                img = img[:, :, 0]

    if img is None:
        raise ValueError(f"Could not load image at {image_path}")

    # Remove extreme outliers commonly found in SAR (specular reflection from ships/urban areas)
    # This prevents the image from becoming completely black when scaled
    p_max = np.percentile(img[img > 0], clip_percentile)
    p_min = np.percentile(img[img > 0], 1.0)
    
    # Clip and scale to 0-255
    img_clipped = np.clip(img, p_min, p_max)
    img_normalized = ((img_clipped - p_min) / (p_max - p_min) * 255.0).astype(np.uint8)
    
    # Convert to 3-channel RGB as expected by YOLO natively
    img_rgb = np.stack((img_normalized,) * 3, axis=-1)
    return img_rgb

def tile_image(image, output_dir, tile_size=640, overlap=100, prefix="tile"):
    """
    Slices a large image into tile_size x tile_size patches with the given overlap.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    h, w, _ = image.shape
    stride = tile_size - overlap

    tile_count = 0
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            # Calculate coordinates
            y1, y2 = y, y + tile_size
            x1, x2 = x, x + tile_size

            # Adjust edge cases
            if y2 > h:
                y1, y2 = max(0, h - tile_size), h
            if x2 > w:
                x1, x2 = max(0, w - tile_size), w

            # Crop tile
            tile = image[y1:y2, x1:x2]

            # If the tile is still smaller (because original image is < tile_size), pad it
            if tile.shape[0] < tile_size or tile.shape[1] < tile_size:
                pad_h = tile_size - tile.shape[0]
                pad_w = tile_size - tile.shape[1]
                tile = cv2.copyMakeBorder(tile, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=[0, 0, 0])

            tile_name = f"{prefix}_y{y1}_x{x1}.jpg"
            tile_path = os.path.join(output_dir, tile_name)
            cv2.imwrite(tile_path, tile)
            tile_count += 1
            
    print(f"✅ Generated {tile_count} tiles of size {tile_size}x{tile_size} in '{output_dir}'")

def main():
    parser = argparse.ArgumentParser(description="Preprocess and tile Sentinel-1 SAR imagery for YOLO inference.")
    parser.add_argument("--input", "-i", type=str, required=True, help="Path to raw Sentinel-1 .tiff / .img / .png file")
    parser.add_argument("--output", "-o", type=str, default="data/inference_tiles", help="Output directory for tiles")
    parser.add_argument("--tile-size", type=int, default=640, help="Size of the square tiles (default 640 for YOLOv8)")
    parser.add_argument("--overlap", type=int, default=100, help="Overlap between tiles in pixels")
    parser.add_argument("--clip-percentile", type=float, default=99.0, help="Percentile to clip to prevent over-darkening")
    args = parser.parse_args()

    print(f"Loading and normalizing SAR image from {args.input}...")
    try:
        img_rgb = load_and_normalize_sar(args.input, clip_percentile=args.clip_percentile)
        print(f"Successfully loaded. Normalized image shape: {img_rgb.shape}")
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    print("Tiling image...")
    tile_image(img_rgb, args.output, tile_size=args.tile_size, overlap=args.overlap)

if __name__ == "__main__":
    main()
