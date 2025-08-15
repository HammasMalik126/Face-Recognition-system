import cv2
import numpy as np
import pickle
import face_recognition
import pyttsx3

# Initialize text-to-speech engine
engine = pyttsx3.init()

# Function to announce names
def announce_name(name):
    if name == 'Hammas':
        engine.say('Hey, korean Boy')
    elif name == "Kashan":
        engine.say("Wassup Burger Boy")
    else:
        engine.say("Hello, cutiepie")
    # engine.say(name)
    engine.runAndWait()

# Step 3: Recognize Faces
def recognize_faces(frame, clf, known_face_names, known_face_encodings, recognized_names, distance_threshold=0.6):
    face_locations = face_recognition.face_locations(frame)
    face_encodings = face_recognition.face_encodings(frame, face_locations)
    names = []

    for face_encoding in face_encodings:
        distances = np.linalg.norm(known_face_encodings - face_encoding, axis=1)
        min_distance = np.min(distances)
        if min_distance < distance_threshold:
            best_match_index = np.argmin(distances)
            name = known_face_names[best_match_index]
            names.append(name)
            if name not in recognized_names:
                recognized_names.add(name)
                announce_name(name)
                print(f"Recognized: {name} with distance: {min_distance}")
        else:
            # If face not recognized, mark it as "Unknown"
            names.append("Unknown")
            print("Face not recognized.")

    # Remove names that are not currently recognized
    removed_names = recognized_names.copy()
    for name in removed_names:
        if name not in names:
            recognized_names.remove(name)

    return face_locations, names

# Step 4: Run the Face Recognition System
def run_recognition_system():
    with open('classifier.pkl', 'rb') as f:
        clf = pickle.load(f)

    with open('encodings.pkl', 'rb') as f:
        known_face_encodings, known_face_names = pickle.load(f)

    recognized_names = set()  # Keep track of currently recognized names

    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture image from camera.")
            break

        face_locations, names = recognize_faces(frame, clf, known_face_names, known_face_encodings, recognized_names)

        for (top, right, bottom, left), name in zip(face_locations, names):
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow('Video', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_recognition_system()
