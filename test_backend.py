import cv2
import numpy as np
import os
from processor import process_video

def create_dummy_video(filename):
    width, height = 640, 480
    fps = 30
    seconds = 2
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))
    
    for i in range(fps * seconds):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Draw a moving circle
        cv2.circle(frame, (50 + i*5, 240), 30, (255, 255, 255), -1)
        out.write(frame)
    
    out.release()

def test_processing():
    input_file = "test_input.mp4"
    output_file = "test_output.mp4"
    
    print("Creating dummy video...")
    create_dummy_video(input_file)
    
    print("Processing video...")
    try:
        process_video(input_file, output_file)
        print("Processing complete.")
        
        if os.path.exists(output_file):
            size = os.path.getsize(output_file)
            print(f"Output file created. Size: {size} bytes")
            if size > 0:
                print("SUCCESS: Output file is not empty.")
            else:
                print("FAILURE: Output file is empty.")
        else:
            print("FAILURE: Output file not found.")
            
    except Exception as e:
        print(f"FAILURE: Processing failed with error: {e}")
    
    # Cleanup
    if os.path.exists(input_file):
        os.remove(input_file)
    # Keep output file for inspection if needed, or remove it
    if os.path.exists(output_file):
        os.remove(output_file)

if __name__ == "__main__":
    test_processing()
