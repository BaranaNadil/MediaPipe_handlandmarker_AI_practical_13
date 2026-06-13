import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


baseOption = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=baseOption, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

# image = mp.Image.create_from_file("hand_1.jpg")
# result = detector.detect(image)

# annotated_image = draw_landmarks_on_image(image.numpy_view(), detection_result)
# cv2_imshow(cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))

# Run detection
image = mp.Image.create_from_file("hand_1.jpg")
result = detector.detect(image)

import cv2

# Define hand landmark connections (same as MediaPipe Hands)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17)                                # Palm base to pinky base
]

def draw_landmarks_on_image(image, detection_result):
    annotated_image = image.copy()
    if detection_result.hand_landmarks:
        for hand_landmarks in detection_result.hand_landmarks:
            landmark_points = []
            for idx, landmark in enumerate(hand_landmarks):
                x = int(landmark.x * image.shape[1])
                y = int(landmark.y * image.shape[0])
                landmark_points.append((x, y))
                # Draw circle
                cv2.circle(annotated_image, (x, y), 4, (0, 255, 0), -1)
                # Add landmark index number
                cv2.putText(
                    annotated_image,
                    str(idx),
                    (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 0, 255),
                    1,
                    cv2.LINE_AA
                )

            # Draw lines between connected landmarks
            for connection in HAND_CONNECTIONS:
                start_idx, end_idx = connection
                if start_idx < len(landmark_points) and end_idx < len(landmark_points):
                    cv2.line(
                        annotated_image,
                        landmark_points[start_idx],
                        landmark_points[end_idx],
                        (255, 0, 0), 2
                    )
    return annotated_image


# Convert to numpy and annotate
annotated_image = draw_landmarks_on_image(image.numpy_view(), result)

# Show image
cv2.imshow("Hand Landmarks", cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
cv2.waitKey(0)
cv2.destroyAllWindows()