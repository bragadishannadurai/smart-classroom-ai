import face_recognition
import cv2
import os

def test_single_image(image_path):
    print(f"Testing image: {image_path}")
    
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return
    
    # Load image
    image = face_recognition.load_image_file(image_path)
    print(f"✅ Image loaded, shape: {image.shape}")
    
    # Try multiple face detection methods
    print("\nTrying HOG model...")
    face_locations_hog = face_recognition.face_locations(image, model="hog")
    print(f"HOG found {len(face_locations_hog)} faces")
    
    print("\nTrying CNN model...")
    try:
        face_locations_cnn = face_recognition.face_locations(image, model="cnn")
        print(f"CNN found {len(face_locations_cnn)} faces")
    except Exception as e:
        print(f"CNN failed: {e}")
    
    # Show image with OpenCV
    img_cv = cv2.imread(image_path)
    if img_cv is not None:
        cv2.imshow("Test Image", img_cv)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    # Test with first image in known_faces
    known_faces_path = r"C:\Users\braga\Downloads\smart-classroom-ai\known_faces"
    if os.path.exists(known_faces_path):
        images = [f for f in os.listdir(known_faces_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if images:
            test_single_image(os.path.join(known_faces_path, images[0]))
        else:
            print("No images found in known_faces folder")
    else:
        print("known_faces folder not found")