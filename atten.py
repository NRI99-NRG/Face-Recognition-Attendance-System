import face_recognition
import cv2
import numpy as np
from datetime import datetime
import os
import csv

video_cap = cv2.VideoCapture(0)

def load_and_encode_image(image_path):
    """Loads an image and returns its face encoding."""
    try:
        image = face_recognition.load_image_file(image_path)
        return face_recognition.face_encodings(image)[0]
    except IndexError:
        print(f"No face found in {image_path}. Please check the image file.")
        return None

bill_encoding = load_and_encode_image("Bill_Gates_-_World_Economic_Forum.jpg")
elon_encoding = load_and_encode_image("Elon_Musk_2015.jpg")
nikhil_encoding = load_and_encode_image("Picture_of_Nikhil_Kamath.jpg")
tata_encoding = load_and_encode_image("licensed-image.jpeg") # Corrected function name

known_face_encoding = [
    enc for enc in [bill_encoding, elon_encoding, nikhil_encoding, tata_encoding] if enc is not None
]

known_faces_names = [
    "Bill Gates",
    "Elon Musk",
    "Nikhil Khamath",
    "Ratan Tata"
]

# Adjust known_faces_names to match the filtered encodings
filtered_known_faces_names = []
if bill_encoding is not None:
    filtered_known_faces_names.append("Bill Gates")
if elon_encoding is not None:
    filtered_known_faces_names.append("Elon Musk")
if nikhil_encoding is not None:
    filtered_known_faces_names.append("Nikhil Khamath")
if tata_encoding is not None:
    filtered_known_faces_names.append("Ratan Tata")

students = filtered_known_faces_names.copy()

face_locations = []
face_encodings = []
face_names = []
s = True

now = datetime.now()
current_date = now.strftime("%Y-%m-%d")

f = open(current_date + '.csv', 'w+', newline = '')
lnwriter = csv.writer(f)

while True:
    _, frame = video_cap.read()
    if frame is None:
        print("Error: Could not read frame from video source.")
        break
    
    # Resize frame of video to 1/4 size for faster face recognition processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    
    # Convert the image from BGR color (which OpenCV uses) to RGB color (which face_recognition uses)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    
    if s:
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
        
        face_names = []
        for face_encoding in face_encodings:
            matches = face_recognition.compare_faces(known_face_encoding, face_encoding)
            name = "Unknown"
            
            face_distance = face_recognition.face_distance(known_face_encoding, face_encoding)
            best_match_index = np.argmin(face_distance)
            
            if matches[best_match_index]:
                name = filtered_known_faces_names[best_match_index]
            
            face_names.append(name)
            
            if name != "Unknown" and name in students:
                students.remove(name)
                print(f"Attendance recorded for: {name}. Remaining students: {students}")
                current_time = now.strftime("%H-%M-%S")
                lnwriter.writerow([name, current_time])
                
    # --- NEW CODE ADDED HERE ---
    # Display the results on the original frame
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        # Scale back up face locations since the frame was scaled down
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4
        
        # Draw a box around the face
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
        
        # Draw a label with a name below the face
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

    cv2.imshow("Attendance System", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
        
video_cap.release()
cv2.destroyAllWindows()
f.close()