import cv2              #libraries: Opencv → webcam, image processing, display
import mediapipe as mp  #mediapipe → AI model for hand detection

cap = cv2.VideoCapture(0)  #Opens the Webcam (0): Default webcam

# Mediapipe hand setup
mp_hands = mp.solutions.hands  #solutions.hands = pre-trained hand detection model
hands = mp_hands.Hands(        #Creates a hand detector object
    max_num_hands=2,           #Detects both hands
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils  #Used to draw dots and lines on the hand

# Landmark indexes for fingers
finger_tips = [8, 12, 16, 20]
finger_joints = [6, 10, 14, 18]

while True:  #infinite loop for live webcam
    success, img = cap.read()  #used to read frames from webcam
    if not success:
        break

    img = cv2.flip(img, 1)  #Flips image horizontally (mirror effect)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    #Mediapipe uses RGB and opencv uses BGR

    results = hands.process(img_rgb)
    #Detects hands, finds 21 landmarks and returns results

    total_fingers = 0  #Stores total finger count (both hands)

    if results.multi_hand_landmarks and results.multi_handedness:
        #checks if hand is detected
        for hand_landmarks, hand_info in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):
            fingers = []  #Stores finger state (open/close)
            hand_label = hand_info.classification[0].label
            #Identifies Left hand or Right hand

            # Thumb logic (simple version)
            if hand_label == "Right":
                if hand_landmarks.landmark[4].x > hand_landmarks.landmark[3].x:
                    fingers.append(1)
                else:
                    fingers.append(0)
            else:  #Left hand
                if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
                    fingers.append(1)
                else:
                    fingers.append(0)

            # Other 4 fingers
            for tip, joint in zip(finger_tips, finger_joints):
                if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[joint].y:
                    fingers.append(1)
                else:
                    fingers.append(0)

            total_fingers += fingers.count(1)
            #Adds count of open fingers from each hand

            mp_draw.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )
            #Draws hand landmarks and connections

    cv2.putText(
        img,
        f"Count: {total_fingers}",
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (0, 255, 0),
        3
    )
    #Displays total finger count

    cv2.imshow("Hand Detection", img)  #Outputs the webcam window

    if cv2.waitKey(1) & 0xFF == ord('q'):  #exits and closes webcam
        break

cap.release()        #Releases webcam
cv2.destroyAllWindows()  #Closes all OpenCV windows

