#!/usr/bin/env python3

import argparse
from pathlib import Path
import cv2
import time
import mediapipe as mp

root = Path(__file__).resolve().parents[2]

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(root/"artifacts"/"hand_landmarker.task")),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2)

camera = cv2.VideoCapture(0)
start_time = time.monotonic()

with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        okay, frame = camera.read()
        if not okay:
            break
        frame = cv2.flip(frame, 1)

        color = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=color)
        ms = int((time.monotonic() - start_time) * 1000)
        result = landmarker.detect_for_video(image, ms)
        h = frame.shape[0]
        w = frame.shape[1]

        for i in result.hand_landmarks:
          for j, k in enumerate(i):
              x, y = int(k.x * w), int(k.y * h)
              if j in(4, 8, 12, 16, 20):
                  cv2.circle(frame, (x, y), 8, (255, 0, 0), -1)
              else:
                  cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

        cv2.imshow("Camera (Escape to quit)", frame)
        if( cv2.waitKey(1) & 0xFF == 27):
            break

camera.release()
cv2.destroyAllWindows()
