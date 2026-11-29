#!/usr/bin/env python3

import argparse
from pathlib import Path
import cv2

camera = cv2.VideoCapture(0)

while True:
    okay, frame = camera.read()
    if not okay:
        break
    frame = cv2.flip(frame, 1)
    cv2.imshow("Camera (Escape to quit)", frame)

    if( cv2.waitKey(1) & 0xFF == 27):
        break

camera.release()
cv2.destroyAllWindows()
