import os
import sys

def main():
    # Get the input videos directory
    input_dir = "input_videos"
    
    # Get all mp4 files in the directory
    video_files = [f for f in os.listdir(input_dir) if f.endswith('.mp4')]
    
    if not video_files:
        print("No video files found in the input_videos directory.")
        return
    
    # Use the first video file
    video_file = video_files[0]
    input_video_path = os.path.join(input_dir, video_file)
    
    # Build the command to run main.py with this video
    command = f'python main.py --input-video "{input_video_path}"'
    
    print(f"Running: {command}")
    os.system(command)

if __name__ == "__main__":
    main()