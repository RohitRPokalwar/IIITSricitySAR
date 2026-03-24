import os
import argparse
from ultralytics import YOLO
import glob

def run_inference(model_path, source_dir, conf_thresh=0.25):
    """
    Load a trained YOLOv8 model and run inference on a directory of images.
    """
    print(f"Loading YOLO model from {model_path}...")
    model = YOLO(model_path)
    
    print(f"Running inference on images in {source_dir}...")
    # Results are saved automatically to runs/detect/predict (or similar)
    results = model.predict(
        source=source_dir,
        conf=conf_thresh,
        save=True,          # Save images with boxes
        save_txt=True,      # Save detection coordinates
        save_conf=True,     # Save confidences
        project="runs/detect",
        name="sentinel_inference",
        exist_ok=True       # Overwrite previous runs if necessary
    )
    
    total_images = len(results)
    total_detections = 0
    images_with_ships = 0
    
    for r in results:
        num_boxes = len(r.boxes)
        total_detections += num_boxes
        if num_boxes > 0:
            images_with_ships += 1
            
    print("\n" + "="*40)
    print("INFERENCE SUMMARY:")
    print("="*40)
    print(f"Total tiles processed: {total_images}")
    print(f"Tiles containing ships: {images_with_ships}")
    print(f"Total ships detected: {total_detections}")
    print("\nOutputs saved to: runs/detect/sentinel_inference/")
    
    if total_images == 0:
        print("Warning: No images processed. Check your source directory.")
        return

    # Qualitative explanation placeholder for the user
    print("\n--- Evaluation Metrics Note ---")
    print("Since this is a blind inference on an unannotated Sentinel-1 scene, we do not have")
    print("ground truth bounding boxes to automatically compute Precision and Recall.")
    print("To compute exact MVP metrics (Precision/Recall):")
    print("1. Manually review a few output tiles in runs/detect/sentinel_inference/.")
    print("2. Count True Positives (correct ships), False Positives (sea clutter/artifacts),")
    print("   and False Negatives (missed ships).")
    print("3. Use the formulas:")
    print("     Precision = TP / (TP + FP)")
    print("     Recall = TP / (TP + FN)")
    print("===============================\n")

def main():
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference on tiled Sentinel-1 SAR images.")
    parser.add_argument("--model", "-m", type=str, default="runs/detect/train/weights/best.pt", help="Path to trained YOLOv8 weights")
    parser.add_argument("--source", "-s", type=str, default="data/inference_tiles", help="Directory containing inference tiles")
    parser.add_argument("--conf", "-c", type=float, default=0.25, help="Confidence threshold for detections")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.model):
        print(f"Error: Model weights not found at {args.model}")
        print("Please ensure the YOLOv8 model has finished training, or provide ")
        print("the correct path to best.pt using the --model flag.")
        return
        
    # We check if directory exists and has some files in it
    if not os.path.exists(args.source):
        print(f"Error: Source directory {args.source} does not exist.")
        print("Please run preprocess_sentinel.py first to generate the tiles.")
        return
        
    run_inference(args.model, args.source, conf_thresh=args.conf)

if __name__ == "__main__":
    main()
