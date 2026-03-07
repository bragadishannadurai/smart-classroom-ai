import os
import sys
import face_recognition
import cv2
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def diagnose_face_issues():
    print("=" * 60)
    print("FACE RECOGNITION DIAGNOSTIC TOOL")
    print("=" * 60)
    
    # Step 1: Check current directory
    current_dir = os.getcwd()
    print(f"\n1. Current working directory: {current_dir}")
    
    # Step 2: Check all possible known_faces locations
    print("\n2. Searching for known_faces folder...")
    
    possible_paths = [
        r"C:\Users\braga\Downloads\smart-classroom-ai\known_faces",
        r"C:\Users\braga\Downloads\smart-classroom-ai\ai-engine\known_faces",
        r"C:\Users\braga\Downloads\smart-classroom-ai\attendance\known_faces",
        os.path.join(current_dir, "..", "known_faces"),
        os.path.join(current_dir, "known_faces"),
        os.path.join(current_dir, "attendance", "known_faces"),
    ]
    
    found_path = None
    for path in possible_paths:
        abs_path = os.path.abspath(path)
        if os.path.exists(abs_path):
            print(f"✅ FOUND: {abs_path}")
            found_path = abs_path
            break
        else:
            print(f"❌ Not found: {abs_path}")
    
    if not found_path:
        print("\n❌ ERROR: Could not find known_faces folder!")
        print("\nPlease create the folder at one of these locations:")
        for path in possible_paths[:3]:
            print(f"  - {os.path.abspath(path)}")
        return
    
    # Step 3: Check contents of known_faces folder
    print(f"\n3. Contents of {found_path}:")
    try:
        files = os.listdir(found_path)
        if not files:
            print("   ⚠️ Folder is empty!")
            return
        
        image_files = []
        for file in files:
            file_path = os.path.join(found_path, file)
            if os.path.isfile(file_path) and file.lower().endswith(('.jpg', '.jpeg', '.png')):
                image_files.append(file)
                print(f"   📷 {file} ({os.path.getsize(file_path)} bytes)")
        
        if not image_files:
            print("   ⚠️ No image files found!")
            return
        
        print(f"\n4. Found {len(image_files)} image files")
        
        # Step 4: Test loading each image
        print("\n5. Testing face detection on each image:")
        successful_encodings = 0
        
        for image_file in image_files:
            image_path = os.path.join(found_path, image_file)
            print(f"\n   Processing: {image_file}")
            
            try:
                # Load image
                image = face_recognition.load_image_file(image_path)
                print(f"     - Image shape: {image.shape}")
                
                # Detect face locations
                face_locations = face_recognition.face_locations(image)
                print(f"     - Face locations found: {len(face_locations)}")
                
                if face_locations:
                    # Get encodings
                    encodings = face_recognition.face_encodings(image, face_locations)
                    print(f"     - Encodings generated: {len(encodings)}")
                    
                    if encodings:
                        successful_encodings += 1
                        print(f"     ✅ SUCCESS: Face encoding created")
                        
                        # Show encoding info
                        print(f"     - Encoding shape: {encodings[0].shape}")
                        print(f"     - Encoding dtype: {encodings[0].dtype}")
                    else:
                        print(f"     ❌ FAILED: Could not create face encoding")
                else:
                    print(f"     ❌ FAILED: No face detected in image")
                    
                    # Try with different parameters
                    print(f"     - Trying with CNN model...")
                    try:
                        face_locations_cnn = face_recognition.face_locations(image, model="cnn")
                        print(f"     - CNN face locations: {len(face_locations_cnn)}")
                    except Exception as e:
                        print(f"     - CNN error: {e}")
                        
            except Exception as e:
                print(f"     ❌ ERROR: {e}")
        
        print(f"\n6. SUMMARY:")
        print(f"   - Total images: {len(image_files)}")
        print(f"   - Successful encodings: {successful_encodings}")
        print(f"   - Failed images: {len(image_files) - successful_encodings}")
        
        if successful_encodings == 0:
            print("\n⚠️ ISSUES DETECTED:")
            print("   - No faces could be detected in any image")
            print("\n   POSSIBLE SOLUTIONS:")
            print("   1. Make sure images contain clear, front-facing faces")
            print("   2. Check image quality (minimum 300x300 pixels recommended)")
            print("   3. Ensure good lighting in the reference photos")
            print("   4. Try with different images")
            print("   5. The face_recognition library might need dlib properly installed")
            
    except Exception as e:
        print(f"   Error reading folder: {e}")

if __name__ == "__main__":
    diagnose_face_issues()