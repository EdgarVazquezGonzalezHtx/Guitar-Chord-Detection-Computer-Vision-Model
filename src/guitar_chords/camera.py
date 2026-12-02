#!/usr/bin/env python3

import argparse
from pathlib import Path
import cv2
import time
import mediapipe as mp
import torch
from PIL import Image
import urllib.request

from guitar_chords import CHORDS
from guitar_chords.data import resnet18_preprocessing
from guitar_chords.model import build_resnet18

root = Path(__file__).resolve().parents[2]
repo = "https://github.com/EdgarVazquezGonzalezHtx/Guitar-Chord-Detection-Computer-Vision-Model"
hand_model_url = ("https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task")

#Download file only if it isn't on the computer yet
def download_if_missing(path, url):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {path.name}.........")
        urllib.request.urlretrieve(url, path)
    return path

parser = argparse.ArgumentParser()
parser.add_argument("--every", type=int, default=5)#every 5 frames
parser.add_argument("--checkpoint", type=Path, default=root/"artifacts"/"merged_ft.pt")
parser.add_argument("--hand", default="Right", choices=("Left", "Right"))
parser.add_argument("--pad", type=float, default=0.07)#extra space for fingers
args = parser.parse_args()

#only download the default model
hand_model = download_if_missing(root/"artifacts"/"hand_landmarker.task", hand_model_url)
if args.checkpoint == root/"artifacts"/"merged_ft.pt":
    download_if_missing(args.checkpoint, f"{repo}/releases/download/v1.0/merged_ft.pt")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
load_checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
model = build_resnet18(pretrained=False)
model.load_state_dict(load_checkpoint["state_dict"])
model.to(device).eval()
pproc = resnet18_preprocessing()

#Square box around a hand's 21 landmarks, in pixels.
def hand_box(hand, w, h, pad):
    xs = [p.x * w for p in hand]
    ys = [p.y * h for p in hand]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2#center of the hand
    box_size = max(max(xs) - min(xs), max(ys) - min(ys)) * (1 + 2 * pad)
    left, right = int(max(cx - box_size / 2, 0)), int(min(cx + box_size / 2, w))
    top, bottom = int(max(cy - box_size / 2, 0)), int(min(cy + box_size / 2, h))
    if right - left < 10 or bottom - top < 10:#hand off screen
        return None
    return left, top, right, bottom

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(hand_model)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2)

camera = cv2.VideoCapture(0)
start_time = time.monotonic()
frame_count = 0
chord_text = ""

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

        box = None
        for n, hand in enumerate(result.hand_landmarks):
            if result.handedness[n][0].category_name == args.hand:
                box = hand_box(hand, w, h, args.pad)

        if frame_count % args.every == 0:
            if box is None:
                chord_text = "No fretting hand"
            else:
                left, top, right, bottom = box
                crop = cv2.flip(color[top:bottom, left:right], 1)   #cut box, un-mirror
                tensor = pproc(Image.fromarray(crop)).unsqueeze(0).to(device)
                with torch.inference_mode():
                    prob = model(tensor).softmax(1)[0]
                index = int(prob.argmax())
                chord_text = f"{CHORDS[index]} ({float(prob[index]):.0%})"
        frame_count += 1

        for i in result.hand_landmarks:
          for j, k in enumerate(i):
              x, y = int(k.x * w), int(k.y * h)
              if j in(4, 8, 12, 16, 20):
                  cv2.circle(frame, (x, y), 8, (255, 0, 0), -1)
              else:
                  cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

        if box is not None:
            cv2.rectangle(frame, box[:2], box[2:], (0, 255, 255), 2)

        cv2.putText(frame, chord_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.imshow("Camera (Escape to quit)", frame)
        if( cv2.waitKey(1) & 0xFF == 27):
            break

camera.release()
cv2.destroyAllWindows()
