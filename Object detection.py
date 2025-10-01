import cv2
import matplotlib.pyplot as plt
import pyttsx3
from ultralytics import YOLO
import cvzone
import threading
import logging

# Initialize the TTS engine
engine = pyttsx3.init()

# Set up logging for pyttsx3
logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')

# Load the YOLO model
model = YOLO('yolov10n.pt')

# Function to find an available webcam
def find_available_camera():
    index = 0
    while True:
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            cap.release()
            return index
        index += 1
        if index > 10:
            return -1

# Find available webcam index
camera_index = find_available_camera()
if camera_index == -1:
    print("Error: Could not find any available webcam.")
    exit()

cap = cv2.VideoCapture(camera_index)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Set up the plot for displaying the image
plt.ion()
fig, ax = plt.subplots()

# Function to handle closing the plot window
def close_event(event):
    if event.key == 'q':
        plt.close(event.canvas.figure)

fig.canvas.mpl_connect('key_press_event', close_event)

# Function for TTS in a separate thread
def speak(text):
    try:
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        logging.error(f"TTS error: {e}")

# Constants for distance calculation
KNOWN_WIDTH = 0.2
FOCAL_LENGTH = 615

# Function to calculate distance
def calculate_distance(known_width, focal_length, perceived_width):
    return (known_width * focal_length) / perceived_width

while True:
    ret, image = cap.read()
    if not ret:
        print("Error: Failed to capture image from webcam.")
        break

    if image is None or image.size == 0:
        print("Error: Captured image is invalid.")
        continue

    results = model(image, conf=0.25)

    # Process the results
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].numpy())
            confidence = int(box.conf[0].numpy() * 100)
            class_detected_number = int(box.cls[0])
            class_detected_name = model.names[class_detected_number]

            # Calculate the perceived width in pixels
            perceived_width = x2 - x1

            # Calculate the distance to the object
            distance = calculate_distance(KNOWN_WIDTH, FOCAL_LENGTH, perceived_width)

            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cvzone.putTextRect(image, f'{class_detected_name} {confidence}% {distance:.2f}m',
                               [x1 + 8, y1 - 12], thickness=2, scale=1.5)

            # Convert class name, confidence, and distance to speech
            speech_text = f'Detected {class_detected_name} with {confidence} percent confidence at {distance:.2f} meters'
            tts_thread = threading.Thread(target=speak, args=(speech_text,))
            tts_thread.start()

    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.pause(0.001)
    ax.clear()

    # Check if the plot window is closed
    if not plt.fignum_exists(fig.number):
        break

cap.release()
plt.ioff()
plt.show()
