import os
import sys

def check_directory_structure():
    print("\n=== Checking Directory Structure ===\n")
    
    # Get current directory
    current_dir = os.getcwd()
    print(f"Current directory: {current_dir}")
    
    # Check if we're in ai-engine folder
    if os.path.basename(current_dir) != "ai-engine":
        print("[WARNING] You don't seem to be in the ai-engine folder")
    
    # Check known_faces location
    possible_paths = [
        os.path.join(current_dir, "..", "known_faces"),  # One level up
        os.path.join(current_dir, "known_faces"),        # Current folder
        os.path.join(current_dir, "attendance", "known_faces"),  # In attendance
    ]
    
    print("\nLooking for known_faces folder...")
    found = False
    for path in possible_paths:
        abs_path = os.path.abspath(path)
        if os.path.exists(abs_path):
            print(f"[FOUND] at: {abs_path}")
            # List contents
            files = os.listdir(abs_path)
            image_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            print(f"  Contains {len(image_files)} image files")
            for f in image_files[:5]:  # Show first 5
                print(f"    - {f}")
            found = True
            print(f"\n[SUGGESTION] Use this path in face_attendance.py:")
            print(f"KNOWN_DIR = r'{abs_path}'")
        else:
            print(f"[NOT FOUND] at: {abs_path}")
    
    if not found:
        print("\n[ERROR] Could not find known_faces folder!")
        print("Please create a 'known_faces' folder in the root directory")
        print("and add student images named like: s001.jpg, s002.jpg, etc.")

if __name__ == "__main__":
    check_directory_structure()