from SmartAttendanceSystem.desktop_app.utils.face_recognizer import FaceRecognizer
import sys
import os

# Fix path to allow imports
sys.path.append(os.getcwd())

print("Initializing FaceRecognizer for Training...")
fr = FaceRecognizer()
print("Starting Training...")
success = fr.train_model(lambda x: print(f"Progress: {x}"))
if success:
    print("Training Successful!")
else:
    print("Training Failed.")
