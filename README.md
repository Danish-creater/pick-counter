# Pick counter

Counts every moving bag once, using the whole picture and the full video. There is no zone to draw. Bags lying still, such as a stack, are not counted.

## Live counting

Windows: double-click `start_windows.bat`, then open http://127.0.0.1:5000

Mac, first time: `python3 -m venv venv`, `source venv/bin/activate`, `pip install -r requirements.txt`
Mac, every time: `source venv/bin/activate`, `python live_app.py --port 5050`, then open http://127.0.0.1:5050

1. Enter the camera: `0` for the first USB or built-in camera, `1` for the next, or an IP camera address such as `rtsp://user:password@192.168.1.20:554/stream`.
2. Choose what to count and press Start counting.

Each bag gets its own number. An orange box means seen, green means counted.

Each count appears with a photo. Press Remove on a wrong one, or Add 1 by hand for a missed one. A red outline means the model was unsure.

Every count and every correction is saved in `logs/`; adding up the `items` column gives the total. "Record clip for training" saves plain camera video in `recordings/`.
Models you train yourself appear in the list once copied into `models/`.
`python live_app.py --host 0.0.0.0` lets other devices on your network open the page. There is no password, so use it only on a trusted network.

## Online on Render

`render.yaml` holds the settings. In Render choose New > Blueprint, pick this repository, and type a password for `APP_PASSWORD` (at least 8 characters). Sign in to the site with any user name and that password.

The online version counts video files, or live from a USB, laptop or phone camera on the device that opens the page. IP (rtsp) cameras work only in the computer version. The counting runs inside your browser, so the video is not uploaded and plays at normal speed on most computers; a slow computer plays it slower so no bag is skipped. Keep the tab open and in front. Download the log before you close the page. If the browser cannot play a video, the server counts it instead (slow, up to 200 MB, and the video is deleted afterwards).
After training a new model, convert it with `yolo export model=best.pt format=onnx imgsz=480 dynamic=True` and put the `.onnx` file in `cloud_models/` and its class names in `cloud_models/classes.json`.

## Trained models included

`moving_bags.pt` (use this first): finds bags on conveyors or in hands, trained on 9 videos plus parts of 3 truck, conveyor and cement warehouse videos. It is weak on camera views it was not trained on.

`loading.pt` and `unloading.pt`: trained on one short clip each, so expect them to work only on that camera view.

Count a video file and save a marked copy:

    python count_video.py --weights models/moving_bags.pt --source clip.mp4 --out result.mp4

- Bags missed: add `--count-conf 0.45`. Other things counted: add `--count-conf 0.7`.
- To count bags that lie still too: add `--min-move 0`.

## Train on more videos

Class names that count as an item: `bag`, `worker_with_bag`, `hand_with_item`. Any other class, such as `worker_empty`, counts as empty.

1. **Install:** `pip install -r requirements.txt`
2. **Get frames:** `python extract_frames.py videos/ frames/ --per-video 150`
3. **Label** in CVAT or Roboflow and export in YOLO format. For close-up hand videos use these two classes (for bags, use the class names listed earlier):
   - `hand_empty`: box around the hand
   - `hand_with_item`: one box around the hand and the item together. If two hands hold one box, draw a box for each hand, each including the whole item.
   - Label blurry hands too. Put whole videos in either train or val, never both.
4. **Train (GPU):** `python train.py dataset/data.yaml`. If memory runs out, add `--batch 8`.
5. **Count:** `python count_video.py --weights best.pt --source clip.mp4 --out result.mp4`
   - Live camera: `--source 0 --show`. The computer must keep up with the camera's frame rate.
   - `events.csv` lists every count. Check rows with confidence below 0.68 by hand.
6. **Measure accuracy:** `python evaluate.py --weights best.pt --truth truth.csv`
   - `truth.csv` columns: `video,items`

Tuning values are at the top of `counter.py`. `python test_counter.py` checks the counting logic.

Limits: the camera must stay still. A bag hidden for more than about a second, or that leaves the picture and comes back, can be counted twice. Bags the model does not recognise are not counted: train on your own videos to fix that.

Licence: Ultralytics YOLO is AGPL-3.0. Check with your company whether commercial use needs their paid licence.
