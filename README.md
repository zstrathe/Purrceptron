<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/purrceptron_logo_white.svg">
    <img src="docs/images/purrceptron_logo_black.svg" alt="Purrceptron" width="420">
  </picture>
</h1>

Purrceptron identifies individual cats at a food bowl using a Raspberry Pi 5 and a
Hailo-10H accelerator. The stock COCO detector on the NPU finds the cat, an INT8
MobileNetV2 on the CPU identifies which cat it is, and each visit is logged with its
start time, end time and duration. An IR camera keeps it working at night.

Everything is driven from one web dashboard on the Pi:

- `pi_dashboard.py` runs on the Pi. It collects training images from the camera,
  provides labeling and bounding-box tools, runs detection and identification
  continuously, and displays the visit log. It launches `deploy/detect.py` and the
  classifier worker.
- Training needs a GPU, so the dashboard sends training jobs to a backend: your own
  Linux or WSL2 PC running the headless `train_worker.py`, or Hugging Face Jobs (a
  pay-per-minute cloud GPU). The trained model comes back to the Pi, which checks it
  and installs it when you click Deploy.

`scripts/install_pi.sh` sets up a freshly flashed Pi from your development machine
over SSH, and `scripts/sync_to_pi.sh` pushes code changes after that.

Design points:

- No detector is trained. A stock COCO-trained YOLOv11m from the Hailo model zoo detects
  cats reliably (in an overnight test it missed about a third as many cat frames as
  hailo-apps' default YOLOv8m, at nearly the same speed), and its bounding box is
  saved alongside every capture. The only
  trained model is the classifier that tells the individual cats apart.
- Once a classifier is deployed, detection-triggered capture saves new images under
  the cat name the classifier confirmed, so each training round has more labeled
  data than the previous one with little manual effort.
- The classifier computes an energy score for every crop and rejects crops that do
  not resemble any cat it was trained on. A visiting cat is reported as "Unknown"
  rather than assigned the nearest known name.
- The classifier is trained with quantization-aware training and exported as an
  INT8 ExecuTorch program (XNNPACK backend), which classifies a crop in about 10 ms
  on one Pi CPU core.

The same approach applies to other animals in the COCO classes (dogs, birds,
horses): set `deployment.tracking_objects` to the detector label and list the
individuals under `cats:`. Animals outside those classes, such as rabbits, would
need a different detector, and the Label tab's auto-detect currently looks for
cats only.

> **License notice:** source-available for noncommercial use only. No redistribution,
> no commercial use, and no use as AI/ML training data. Models you train with this
> software are for your own noncommercial use only. See [License](#license).

## Contents

- [How it works](#how-it-works)
- [Hardware](#hardware)
- [Software requirements](#software-requirements)
- [Quick start](#quick-start)
- [Pi dashboard](#pi-dashboard)
- [Training from the Pi](#training-from-the-pi)
- [Backups](#backups)
- [How training works](#how-training-works)
- [Inference details](#inference-details)
- [Configuration reference](#configuration-reference)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Known limitations](#known-limitations)
- [Contributing](#contributing)
- [License](#license)

## How it works

The system is a loop between the two machines. The Pi captures training images
while it runs; the training machine turns them into a classifier; the classifier
goes back to the Pi, where it identifies cats and files new captures under their
names, so the next round of training needs less manual labeling.

```mermaid
flowchart TB
    subgraph PI["Raspberry Pi 5 + Hailo-10H"]
        DET["Stage 1<br/>Every camera frame runs through a stock<br/>COCO-trained YOLOv11m on the Hailo NPU;<br/>only the 'cat' class is kept. Output per cat:<br/>a bounding box + a tracking ID that persists across frames"] --> GATE{"At the food bowl?"}
        GATE -- "yes: bounding box overlapped the bowl<br/>region of interest (ROI) for 5 frames" --> MODEL{"Classifier deployed<br/>and enabled?"}
        MODEL -- "not yet: save unlabeled images<br/>to build the first dataset" --> CAP["Training image saved<br/>frame + bounding-box JSON<br/>(at most one every 15 s)"]
        MODEL -- yes --> CLS["Stage 2<br/>Run the trained model (INT8 MobileNetV2, Pi CPU)<br/>on the bounding-box crop resized to 224x224.<br/>Output: a probability for each cat name, and an<br/>energy score (-logsumexp of the raw outputs: low when<br/>one output dominates, high when the model is unsure)"]
        CLS --> KNOWN{"Is the calculated energy<br/>score low enough to be<br/>a known cat?"}
        KNOWN -- "no: score above the threshold set at training<br/>(99% of validation images fall below it),<br/>skipped, not counted as a vote" --> UNK["Reported as Unknown<br/>(after 5 rejections in a row)"]
        KNOWN -- yes --> TALLY["Add the guess to the last 10 votes.<br/>Confirmed when one cat has 6+ votes<br/>and their average confidence<br/>is above the threshold"]
        TALLY --> VOTE{"Identity confirmed?"}
        VOTE -- "not yet" --> WAIT["Not confirmed yet:<br/>classify the next crop"]
        WAIT --> CLS
        WAIT --> REFINE
        VOTE -- yes --> ID["Cat identified:<br/>log the visit"]
        ID --> LOG[("Visit log: cat name,<br/>arrival = first frame at the bowl,<br/>departure = last frame at the bowl")]
        ID --> REFINE
        UNK --> REFINE
        REFINE["Optional: keep saving training images<br/>to refine the next model.<br/>Images are saved under the cat's name once the visit<br/>is confirmed; earlier images from the visit are renamed then.<br/>Images taken while crops are rejected<br/>stay unlabeled for review"] --> CAP
    end
    CAP --> LABEL["Pi dashboard, Label tab: check which cat<br/>each image shows, add or fix bounding boxes<br/>(auto-detect fills in missing ones)"]
    LABEL --> PREP["Pi: crop each bounding box, resize to 224x224,<br/>split train/val by capture session<br/>so near-duplicate frames stay on one side"]
    subgraph PC["Training backend: your PC or Hugging Face Jobs (CUDA)"]
        TRAIN["Fine-tune MobileNetV2 on the labeled crops:<br/>head warmup, partial fine-tune, quantization-aware training.<br/>Export INT8 ExecuTorch program + class list +<br/>energy threshold (99th percentile of validation energies)"]
    end
    PREP -- "crops sent as a job" --> TRAIN
    TRAIN -- "model + threshold sent back; the Pi checks<br/>it loads, then installs it on Deploy" --> CLS
```

1. hailo-apps runs a GStreamer pipeline with YOLOv11m on the Hailo-10H, plus a
   tracker that gives each detection a persistent ID. Detections whose label is not
   in `deployment.tracking_objects` (default `["cat"]`) are discarded.
2. A detection is passed to the classifier only after it has overlapped the
   configured bowl region for `classifier.stability_frames` consecutive frames.
3. The crop is resized to 224x224 and classified by MobileNetV2 in a separate
   process on one CPU core, at most once per `classify_interval_seconds`.
4. The classifier can only choose among the cats it was trained on, so it always
   names one of them, even for a cat it has never seen. The softmax confidence does
   not help here: softmax rescales the outputs to sum to 1, so an unfamiliar cat
   whose raw scores are all weak can still come out as "90% Cat1". To catch that,
   each prediction is checked a second time with an energy score computed from the
   same raw outputs (logits), before softmax throws their magnitude away. The energy
   is `-log(sum(exp(logits)))`: one strong logit, which is what the trained cats
   produce, gives a low energy; uniformly weak logits, typical of an unfamiliar
   cat, give a high one (Liu et al., 2020, "Energy-based Out-of-distribution
   Detection"). It costs nothing at runtime because it reads the forward pass the
   classifier already ran. The threshold comes from training: the exported INT8
   model scores every validation image, and the cutoff is set so that 99% of them
   pass (`energy_ood_percentile`). It is stored in the model file. A crop whose
   energy is above the threshold is rejected and does not vote, so an unfamiliar cat
   is reported as Unknown instead of being given the nearest known name.
5. A rolling window of predictions confirms an identity once one cat holds a
   majority and the average confidence is above `confidence_threshold`.
6. Each confirmed visit is written to `classifier_log.db` with the cat, the time of
   the first and last frame it was seen at the bowl, the duration, average
   confidence and frame count. The Pi dashboard lists these by day with total
   tracked time per cat.
7. If detection capture is enabled, stable in-bowl detections are saved with their
   bounding box in a JSON sidecar, ready for the next training round. An image is
   named after the cat the current visit was confirmed as, the same cat the visit
   log records. Images taken earlier in the visit, while the vote was still
   undecided, are saved to `unlabeled/` and moved into the cat's folder once the
   visit is confirmed. Images taken while crops are being rejected by the energy
   check stay in `unlabeled/` for manual review, because the rejection may be a
   different cat.

## Hardware

**Raspberry Pi side (capture and inference)**

- Raspberry Pi 5
- [Raspberry Pi AI HAT+ 2](https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html)
  with the Hailo-10H accelerator (40 TOPS INT4)
- USB camera. Built and tested with the
  [Arducam B0205 1080P Day & Night Vision USB Camera](https://www.amazon.com/dp/B0829HZ3Q7)
  (2MP, IR LEDs, automatic IR-cut switching), which lets detection run in the dark.
  Other USB cameras should work.

**Training side**

- A Linux or WSL2 machine. An NVIDIA GPU with CUDA is recommended but not
  required: without one, training and auto-detect run on the CPU, much more
  slowly. Quantization-aware training uses the GPU too; the final INT8 export runs
  on the CPU.

## Software requirements

**Pi**

- 64-bit Raspberry Pi OS (trixie) with the AI HAT+ 2 drivers (`hailo-h10-all` from
  the Raspberry Pi apt repository). `scripts/install_pi.sh` installs them;
  `scripts/setup_pi.sh` run on its own expects them to be there.
- [hailo-apps](https://github.com/hailo-ai/hailo-apps). `setup_pi.sh` clones it into
  `hailo-apps/` inside the project, checks out the commit this project runs on
  (29acd11, with HailoRT 5.1.1), and runs its installer. To use a newer hailo-apps
  with a newer HailoRT, set `HAILO_APPS_COMMIT` when running `setup_pi.sh`.
- Everything runs in the single Python virtual environment that hailo-apps creates
  (`hailo-apps/venv_hailo_apps`), activated with `cd hailo-apps && source setup_env.sh`
  (it finds the venv relative to the folder it's sourced from).
  `setup_pi.sh` installs `requirements-pi.txt` (Flask, OpenCV, NumPy, PyTorch, PyYAML)
  and the ExecuTorch runtime the classifier uses into it. ExecuTorch is installed
  without its declared dependencies, which are only needed for exporting models;
  after updating an existing Pi, run those two `pip install` lines from
  `setup_pi.sh` again in the activated venv.

**Training machine**

Only needed for the Local PC backend (Hugging Face Jobs needs no machine of your
own), and to push code to the Pi:

- Linux, or WSL2 on Windows (the tested setups), with `rsync` and `ssh`.
- For the worker, either:
  - Docker with the NVIDIA Container Toolkit (recommended). `compose.worker.yaml`
    builds an image from the same `pytorch/pytorch` base image Hugging Face jobs use
    and installs `requirements-training.txt` into it, so every package version is
    pinned in one place. The GPU driver must support CUDA 12.6.
  - Or Python 3.10 or newer (developed on 3.12): `scripts/setup_training.sh`
    creates `venv_train` and installs `requirements-training.txt` (PyTorch,
    torchvision, ExecuTorch and torchao, Albumentations, scikit-learn, OpenCV,
    Flask, PyYAML). The default PyTorch build there needs a driver that supports
    CUDA 12.8. Start the worker with `venv_train/bin/python train_worker.py`; it
    runs every job with that Python.

## Quick start

```bash
# ── On the training machine ─────────────────────────────────────────────
git clone https://github.com/zstrathe/Purrceptron.git
cd Purrceptron
bash scripts/setup_training.sh          # creates venv_train, reports your GPU

cp configs/project.yaml.example configs/project.yaml
# Edit configs/project.yaml: list the cat names under "cats:", set camera.device.

# ── Flash the Pi's card ─────────────────────────────────────────────────
# Raspberry Pi Imager: Raspberry Pi OS (64-bit). In its settings set a hostname,
# user name, Wi-Fi and the Wi-Fi country, and turn on SSH: either paste this
# machine's ~/.ssh/id_ed25519.pub for key login, or use a password. Boot the Pi.

# ── Back on the training machine ────────────────────────────────────────
./scripts/install_pi.sh <user>@<pi-hostname>
# Updates the OS, installs the Hailo runtime, copies the project (including
# project.yaml), runs setup_pi.sh, reboots when needed, starts the dashboard at
# every boot (asks first) and checks the result. It offers to create an SSH key,
# add it to the Pi, and save the Pi's address in .env for the other scripts.
# Then open http://<pi-hostname>:5003

# In the browser: while a cat eats, the Capture tab asks "Who is this?"; tap
# its name (or press 1-3) and images are saved under that name until it leaves.
# Turn on "Save images automatically" to also keep unnamed visits. Aim for 300+
# images per cat. On the Label tab, check the cat's name on the images ("Label not checked") and
# give images without a bounding box one.

# ── Back on the training machine (for the Local PC backend) ─────────────
echo "WORKER_TOKEN=$(openssl rand -hex 24)" >> .env
scripts/worker.sh                       # GPU worker in Docker on port 5004; shows its output
# (without Docker: venv_train/bin/python train_worker.py)
# The Pi must reach this port; under WSL2 run scripts\windows_port_forward.ps1
# once as administrator (see "Training from the Pi").

# ── In the Pi dashboard ─────────────────────────────────────────────────
# Training tab: choose Local PC, enter the PC's address, the port (5004, or
# 5005 through the WSL port forward) and the token, press Test connection,
# then Save. Press Start training and wait for it to finish; then press
# "Use this model". Turn on "Identify cats" on the
# Capture tab: the banner under the live view shows who is there.
```

`sync_to_pi.sh` pushes `configs/project.yaml` too, so edit it on the training machine.
Restart the dashboard afterwards to load the new code (see "Starting at boot"), or
push and restart in one go:

```bash
./scripts/update_pi.sh          # copy the code, restart the dashboard, check it answers
./scripts/update_pi.sh --deps   # also install new Python packages (when requirements-pi.txt changed)
```
Settings changed in the Pi dashboard are stored separately in `configs/runtime.yaml`
on the Pi, which is never synced, so they survive the next push.

**By hand instead of `install_pi.sh`:** on the Pi, `sudo apt install hailo-h10-all`
and reboot. On the training machine, `ssh-copy-id <user>@<pi-hostname>`, put
`PI_USER`, `PI_HOST` and `PI_REMOTE_DIR` in `.env`, and run
`./scripts/sync_to_pi.sh`. Then on the Pi, in the project folder,
`bash scripts/setup_pi.sh` (reboot once when it says so, then run it again), and
either `bash scripts/install_service.sh` or start the dashboard yourself:
`cd hailo-apps && source setup_env.sh && cd .. && python pi_dashboard.py`.

### Starting at boot

`install_pi.sh` and `restore_pi.sh` offer to install the systemd service
`cat-dashboard` (`scripts/install_service.sh` on the Pi does the same). It runs
`pi_dashboard.py` in the hailo-apps venv as your user, restarts it if it crashes,
and appends its output to `logs/pi_dashboard.out`.

It also forwards port 80 to the dashboard (an nftables rule), so it is reachable
at **http://\<hostname\>.local**, and `http://<hostname>.local:5003` keeps working.
With `web_ui.local_name` set, the Pi also announces that second name on the
network (through Avahi, like its own hostname): `http://<local_name>.local`. Some devices don't resolve
`.local` names at all (WSL among them); use the Pi's IP address there. On the Pi:

```bash
systemctl status cat-dashboard                # running?
tail -f logs/pi_dashboard.out                 # its output
sudo systemctl restart cat-dashboard          # load new code after sync_to_pi.sh
sudo systemctl stop cat-dashboard             # stop until the next boot
bash scripts/install_service.sh --remove      # go back to starting it by hand
systemctl status cat-dashboard-name cat-dashboard-port80   # the name and port 80
```

## Pi dashboard

`pi_dashboard.py` runs on the Pi and serves on port 5003. It starts `deploy/detect.py`
as a subprocess from inside `hailo-apps/` with `setup_env.sh` sourced, restarts it if
it crashes, and has it reload just the identification worker when the model file is
created or replaced (Deploy, Switch back, or a copy by hand); the camera keeps
running. The tabs
are Capture, Label, Training and Backup.

```bash
python pi_dashboard.py --no-camera        # review only, no detection pipeline
python pi_dashboard.py --host 0.0.0.0 --port 8080
python pi_dashboard.py --config alt.yaml
```

### Capture tab

Built for watching, with everything you set up one click away.

**Always shown:**

- **The live view** (a JPEG preview the browser polls about 15 times a second, with
  bounding boxes on detected cats). Each cat in the region of interest has its name
  on its bounding box, in its colour: "Cat1", "Cat1?" while the vote is still open,
  or "?" when it isn't known. Under the view, **who is in view**, one row per cat
  in the region: the cat's
  name with how many of the recent frames agreed (`Cat1 · 9 of the last 10 frames`),
  "Cat1?" while it is still unsure, "Unknown cat" when the model rejects the crop,
  or "Waiting for a cat...". When detection isn't running, the view
  says so instead of showing the last frame.
- **"Who is this?"** When no model names a cat in the region of interest, its row
  shows a button per cat. With no model yet, or identification off, it asks as soon
  as a cat is in view. While a model is working it asks only once the model gives
  up on that cat: its crops are rejected ("Unknown cat"), a full vote window (10
  crops, about 10 seconds) passes with no winner, or the name it votes for belongs
  to another cat already in view. Until then the row shows the model's guess
  ("Cat1?"). Tapping a name (or pressing `1` to `9`, when exactly one row is asking)
  names that cat's visit: an image is saved under that name every
  `collection.auto_capture_interval_sec` seconds (default 3) while it is in the
  region, with its bounding box marked for training; its images saved as Unlabeled
  earlier in the visit move to that name; and they all count as checked on the
  Label tab. The name stays with the cat through a short dropout (a new visit that
  is the only one in view within 10 seconds takes it), and ends once the cat has
  been out of view for 10 seconds, so it is never left on for the next one. Tapping
  another name corrects it (the visit's images move along); Stop ends it early.
  This is the quickest way to collect labeled images before the first model,
  without labeling them afterwards.
- **Three status chips:** Detection (with a Restart button when it has stopped),
  Identification (and which model is deployed), and Saving (whether images are
  being saved, and "Saving this visit as Cat1" while a visit is named). Clicking a
  chip opens its section of the controls.
- **Today** (sidebar): each cat's time in view and the day's visits from
  `classifier_log.db`. The arrows step through earlier days.

**Controls** (the button at the right of the chips; the page remembers whether you
left it open, and starts closed once a model is deployed):

- **Collect Training Images:** "Save images automatically" saves an image whenever a
  cat is in the region of interest, at most one image per cat every N seconds ("Time
  between images"). With identification on they are saved under the identified
  cat's name, or as Unlabeled when unsure. **Which to save** (needs identification)
  keeps All, only Identified, or only Unidentified images; Unidentified collects
  exactly the images the model struggles with, the most useful ones to label for
  the next model. Then the images per cat against `collection.min_images_per_cat`
  (the target, default 300; training itself needs far fewer).
- **Identification:** on/off (only the identification worker starts or stops; the
  camera keeps running, so its IR-cut filter doesn't click), which model is deployed and its
  accuracy, and the **region of interest**: the part of the picture to watch (a food
  bowl here; a bed or a feeder works the same way). Draw drags a rectangle on the
  live view, Show overlays it, and "Bounding box overlap" sets how much of the
  region a detected bounding box must cover to count as being in it. Not drawn means the whole picture. "Certainty needed" is how sure the model
  must be to name a cat (applies within seconds). Saved to `runtime.yaml`. A visit
  in progress when identification stops (switched off, or a new model loading) is
  dropped rather than logged without an end; so are visits left open by a restart,
  crash or power cut.
- **Detection:** status, Restart detection, and View log (the latest lines, and
  earlier logs from `logs/detection/`).

The wording follows the animal you watch: the optional `subject` block in
`configs/project.yaml` sets it and its plural (default: the first of
`deployment.tracking_objects`, so `cat`). For dogs, set `tracking_objects: [dog]`;
the dashboard then says "Identify dogs", "Waiting for a dog...", and so on.

### Label tab

Checks which cat each image shows and where it is (its bounding box). The image is
on the left, a resizable image browser on the right, grouped by folder (each cat,
and Unlabeled), with each bounding box drawn on its thumbnail.

- **Which cat:** one button per cat (keys `1` to `9`) moves the image to that cat's
  folder; **Looks right** (`Enter`) keeps the label; **Move to trash** (`x`) moves the
  image and its sidecar to `data/trash/`. Each marks the image reviewed and shows
  the next one.
- **Where:** drag on the image to draw a bounding box; it is saved at once, in the
  same sidecar format the Pi's capture writes. Only images with a bounding box can be
  used for training. **Reset bounding box** (`r`) removes one you drew,
  auto-detected or swapped, bringing back the one the Pi saved, if any.
- **Two cats in one picture:** an image trains on one cat, the one in its bounding
  box, but the Pi also saves the other bounding boxes it found in the picture.
  They're drawn dashed and numbered (2, 3, ...), with a row under the cat buttons
  for each:
  - **Save it as** a cat (`Shift`+`1` to `9`): saves a copy of the picture in that
    cat's folder, cropped to that bounding box, so training gets both cats. The copy
    keeps the capture time in its name, so the test set keeps both on the same side,
    and it counts as checked (a person named it). The row then says "Also saved as".
  - **Swap**: the dashed bounding box is this image's cat. Older captures listed
    every bounding box together and training cropped the most confident one, which
    can be the wrong cat or a bounding box around most of the frame.
  - **Not another cat** (`o`): the same cat, part of it, or no cat. The detector
    often adds a second bounding box around most of the frame; this stops offering
    it. **Reset bounding box** brings dismissed ones back.

  The "Two cats" filter lists the pictures with a bounding box still to decide.
- **Auto-detect:** runs a COCO-pretrained torchvision Faster R-CNN (ResNet50 FPN v2),
  too heavy for the Pi, on the training backend. With the Local PC backend,
  "Auto-detect bounding box" (`a`) asks `train_worker.py` for the current image's
  bounding box (the first request loads the model, about 20 seconds). "Auto-detect
  missing bounding boxes" sends every image without one as a single job, on either
  backend; an image you annotate while it runs is left alone.
- **Filters:** "Label not checked" (images saved automatically whose name nobody has
  confirmed, marked with a dot; checking is optional, training uses them either way), "No
  bounding box", "Two cats" (see above), "All", and chips per folder. `n`/`p` or the arrow keys step through
  the filtered list.
- **Dates:** every thumbnail shows when it was captured, faintly in its corner, and
  the large image shows the full date and time. Sort newest or oldest first (within
  each folder group), and limit the list to a date range with From / to; the filter
  counts follow the range. The time is the image file's, which moves, relabels and
  restores keep (filename timestamps mix UTC and local time).
- **Several at once:** Ctrl/Cmd-click or right-click thumbnails to select them,
  Shift-click for a range, then label them or move them to the trash together.
- **Group by cat:** two buttons under the image open a popup that groups crops,
  so a whole group is named or confirmed in one go:
  - **Sort unlabeled by cat**: the images in Unlabeled, grouped by how the cat
    looks; name each group.
  - **Confirm labels in groups**: images in the cat folders whose label nobody has
    checked yet (most were labeled by the classifier), one group per label.
    Confirming a group (`Enter`) marks its images checked and **never changes a
    label**. Labels change only for images you pick: one at a time in the large
    view (`1` to `9`), or Ctrl-selected crops with "Relabel selected as" (it asks
    first, with the count).

  Each crop is first *described*: an "embed" job on the training backend runs it
  through DINOv2 (ViT-S/14 with its ImageNet head, Meta's Apache-2.0 weights) and
  returns 1000 numbers that capture how the cat looks. The Pi keeps them in
  `data/embeddings/`, so only new images need describing later; with a GPU the first
  run over about 5,400 images took under a minute and a half, most of it cropping
  and sending. Checked images are the reference:
  - in Sort mode each crop joins the cat its nearest checked images belong to
    (99.6% right on this project's captures, 92% infrared); crops whose nearest
    checked images don't agree go to an "Unsure" group. Before any image is
    checked, crops are split into as many look-alike groups as there are cats
    (k-means); "+" makes more, smaller groups, "-" goes back to one per cat.
  - in both modes, crops that look out of place are marked and shown first, most
    doubtful first: nearest checked images belong to another cat ("looks like"),
    nearest checked images disagree ("not sure"), or unlike the rest of the group
    ("odd one"). They are left out of the group until you put them back. A
    "looks like" crop is only ever put back by clicking it, never by a Shift-click
    range or "Put back the rest".

  In the popup, click a crop to leave it out or put it back (Shift-click for a
  range), Ctrl-click to select crops, or Split a group. In Sort mode, drag
  selected crops onto another group, then name a group with a cat button (`1` to
  `9`); its left-out crops move to a "Left out" group, and Trash (`x`) is for false
  detections. To look closer, use the expand button on a crop (or Space over it,
  or double-click): the crop large next to the whole picture with its bounding box;
  arrow keys step through the group, Space leaves the crop out or puts it back,
  `1` to `9` confirm or label just that image. Everything counts as checked exactly
  like labeling on the Label tab (and as confirmed for automatic retraining).
  **Undo** (`u`) reverses the popup's last action: confirmations are taken back,
  relabeled or trashed images move back to where they were.

Thumbnails are generated once and cached under `data/raw/.thumbnails/`.

### Training tab

Two cards answer the main questions, and everything else is folded below them.

- **Model in use:** when it was trained, how accurate it is (on visits it never saw
  while training), overall and per cat. When a newer trained model is ready, it is
  offered with **Use this model** and a per-cat comparison. "Go back to the model used
  before" undoes the last switch. Other trained models are listed under it.
- **Train a new model:** how many labeled images were added since the model in use was
  trained (none means a new model would come out about the same), the images per cat,
  where training runs and how long it took last time, and **Start training**. While a
  job runs, the same card shows its steps in plain words (preparing images, sending,
  waiting for the trainer, training, fetching the model, checking it on the Pi) and
  how far training is ("Phase 2 of 3 (fine-tuning), epoch 12 of 40"), with Cancel and
  the log. When it finishes, the result and **Use this model** appear there.
- **Automatic retraining** (folded): turn nightly retraining on, choose the time and how
  many new confirmed images make a night worth training, and see the next check and
  what the last one did. See [Automatic retraining](#automatic-retraining).
- **Folded below:** where training runs (opened by "Set up where training runs" the
  first time), "Check how reliable training is" (trains several models, each checked
  on different visits, and shows the spread), training settings, training curves
  (accuracy on unseen visits, per cat, and loss; optionally against another training),
  and the history (the last five jobs; Show all for the rest).

See [Training from the Pi](#training-from-the-pi).

### Backup tab

Sets up nightly backups of the Pi's data to the PC or Hugging Face, shows the last
result and the snapshots, and runs a backup on demand. See [Backups](#backups).

## Training from the Pi

The Pi dashboard's Training tab runs a whole training round: the Pi packages its
labeled images, sends them to a training backend, gets the model back, checks it,
and deploys it when you click Deploy.

```mermaid
flowchart LR
    A["Pi: crop + split<br/>labeled images"] --> B["bundle.tar.gz<br/>crops + train code + manifest"]
    B --> C["Backend runs<br/>train/run_job.py"]
    C --> D["results.tar.gz<br/>model + metrics"]
    D --> E["Pi: load-test model<br/>with its ExecuTorch runtime"]
    E --> F["Deploy / Roll back"]
```

1. **Package (on the Pi).** `train/crop_images.py` and
   `train/prepare_classifier_dataset.py` run on `data/raw/<cat>/` at low priority,
   kept off the classifier's CPU core. Only images with a bounding-box sidecar
   count. Crops of [test-set](#the-test-set) images are set aside on the Pi and
   never sent. The 224x224 crops, a copy of `train/` and `utils/`, and a manifest (cats,
   `classifier_training` settings, the Pi's torch and ExecuTorch versions) are
   packed into one tarball, typically a few MB to a few tens of MB. Crops are kept
   in `data/crop_cache/` and reused by later jobs while the image, its bounding box
   and the padding are unchanged, so only new or edited images are cropped again.
   The tarball is built in RAM (`/dev/shm`) when it fits and deleted after upload.
2. **Train (on the backend).** Every backend runs the same `train/run_job.py`
   from the bundle, which runs the bundled `train_classifier.py`. The bundled copy
   writes only inside the job's folder, so a job never overwrites the PC's own
   `models/cat_classifier.pte`.
3. **Check (on the Pi).** The returned model must load with the Pi's ExecuTorch
   runtime, embed the configured cat names and an energy threshold, and produce
   one output per cat. A model that fails is never offered for deployment. A model
   that passes is then scored on the test set the way the live view uses it (a wrong
   cat and an "unknown cat" rejection both count as wrong), along with the model in
   use when that one was also trained without the test set.
4. **Use it.** The finished job, and the Model in use card, compare the new model's
   accuracy on unseen visits, overall and per cat, with the one in use, and "Use this
   model" installs it. The current model is kept as `models/cat_classifier.prev.pte`;
   "Go back to the model used before" swaps the two (pressing it again swaps back).
   The new model loads within seconds; the camera keeps running.
   Models are ExecuTorch `.pte` files; an older TorchScript `cat_classifier.pt` is
   not used, so after the switch there is nothing to roll back to until a second
   `.pte` has been deployed.

The same path runs two other kinds of job: **cross-validation** (the Training tab's
"Check how reliable training is"; it sends the crops unsplit, trains one model per
fold with `train/cross_validate.py`, and shows the per-model table and the spread) and **auto-detect** (the
Label tab's "Auto-detect missing bounding boxes"; it sends the images that have no
bounding box and writes the results into their sidecars).

**Settings.** The Training Settings panel edits the `classifier_training` values
(epochs, learning rates, augmentation, class balance, unknown-cat percentile) and
`classifier.crop_padding`. They are saved to the Pi's `runtime.yaml` and travel to
the backend in each job.

**Curves.** Every training job brings back its `results.csv`. Pick a job under
Training Curves to see loss, accuracy and per-cat validation accuracy for all
phases or one phase, and "Compare with" an earlier job to overlay its validation
curves.

Job state is saved to `data/training_jobs/<job_id>/state.json`, so restarting the
Pi dashboard while a job runs resumes watching it. Logs go to
`logs/training_jobs/`. One job runs at a time.

### The test set

The accuracy on unseen visits that each training reports comes from its own
validation split, drawn again every job; the same split also picks the best epoch.
So two models' numbers are not measured on the same images and can't be compared
exactly. For that, a share of capture sessions (`classifier_training.test_frac`,
15%) is kept out of every training for good:

- Sessions are assigned once, by a hash of their first image, and never move; the
  assignment is saved in `data/raw/.test_set.json` (included in backups). An image
  keeps its side when it is relabeled to another cat. New images that belong to an
  already assigned session join its side.
- Only images a person confirmed are scored, but every image of a test session is
  left out of training, so near-identical frames of one visit can't leak.
- A model deployed from a job before this existed was trained on everything, so its
  test score would be inflated; it is never compared automatically. Every job since
  records that it left the test set out (`excludes_test_set` in the job state and in
  `models/cat_classifier.meta.json`).

### Automatic retraining

Off by default; turned on in the Training tab's Automatic retraining panel
(`auto_retrain` in `runtime.yaml`). Every night at the set time it:

1. Skips the night when fewer than `min_new_images` new **confirmed** images
   (outside the test set) came in since the last training, or when any cat has
   fewer than `training_backend.min_images_per_cat` of them.
2. Checks that the backend answers before preparing anything; if not (the PC is
   off, say), it tries again every hour until the next night.
3. Trains on confirmed images only. Confirmed means a person chose or kept the
   label: the Label tab (labeling, or keeping the label shown) or naming a visit
   with "Who is this?". Images the classifier labeled itself (detection capture,
   and captures named once the visit's vote settles) are left out until someone
   confirms them on the Label tab; training on them would mostly teach the model to
   agree with its own guesses, mistakes included. Skip on the Label tab doesn't
   confirm an image (skips from before this was added were saved like confirmations
   and still count).
4. Scores the new model and the model in use on the test set, and deploys the new
   one only if it gets at least as many test images right overall, no cat gets
   fewer right, and every cat has at least `min_test_per_cat` confirmed test images.
   Otherwise the model waits under Model in use with the reason. The model it
   replaces stays available through "Go back to the model used before".

The first automatic model after upgrading is never deployed automatically, because
the model in use was trained on the test set too; deploy it once by hand. With the
Hugging Face backend each nightly run is billed like any other job; nights without
enough new confirmed images cost nothing.

### Backends

| Backend | Cost | Where your images go | Setup |
|---|---|---|---|
| Local PC | Free | Your network only | `WORKER_TOKEN` in the PC's `.env`; PC reachable from the Pi |
| Hugging Face Jobs | Billed per minute from prepaid credits; a full training is about $0.15 (12 min on the default L4) | A private HF bucket, deleted after the model is downloaded | HF account with credits; a write token |

Pick the backend, fill in its settings, and press **Test connection** on the
Training tab, then **Save**. Tokens are stored in `configs/secrets.yaml`
(gitignored, owner-only permissions) and are never sent back to the browser;
other settings go to `configs/runtime.yaml`.

**Local PC.** `train_worker.py` runs on the PC and does the jobs the Pi sends. It
has no web page of its own. It runs on Linux or in WSL2, either in Docker
(recommended: one image pins every package, built from the same base image
Hugging Face jobs use) or from `venv_train`.

1. Put a token in the PC's `.env` (a line `WORKER_TOKEN=<any long random string>`;
   `openssl rand -hex 24` makes one).
2. Start the worker. With Docker, `scripts/worker.sh` does the usual things:
   ```bash
   scripts/worker.sh            # start it if needed, then show its output live
                                # (Ctrl+C stops watching; the worker keeps running)
   scripts/worker.sh run        # run it in this terminal; Ctrl+C stops the worker
   scripts/worker.sh status     # container state, GPU and versions, recent jobs
   scripts/worker.sh stop       # stop it (a running job is cancelled)
   ```
   It wraps `docker compose -f compose.worker.yaml` (`up -d --build`, `logs -f`,
   `down`), which also work directly.
   The container restarts with Docker (`restart: unless-stopped`). The project
   folder is mounted read-only, so a code update needs only
   `docker compose -f compose.worker.yaml restart`; a changed
   `requirements-training.txt` needs `up -d --build`. Job folders and downloaded
   model weights live in Docker volumes. `WORKER_PORT=5006 docker compose ...`
   publishes another port.

   Without Docker:
   ```bash
   bash scripts/setup_training.sh
   venv_train/bin/python train_worker.py         # --port to change 5004
   ```
   Either way it prints the GPU and the torch and ExecuTorch versions it found, and
   refuses to start without a token or without ExecuTorch. Stopping it (Ctrl+C, or
   `docker compose ... down`) also stops any job it is running.
3. Make the worker reachable from the Pi.
   - Linux PC: allow port 5004 in its firewall, if it has one. The Pi uses port 5004.
   - WSL2 on Windows 10, or with WSL's default networking: run once, in an
     administrator PowerShell:
     ```powershell
     powershell -ExecutionPolicy Bypass -File scripts\windows_port_forward.ps1
     ```
     It forwards LAN port 5005 to the worker in WSL and opens 5005 in the firewall
     for Private networks. Nothing needs updating after reboots. The Pi uses port
     5005. `-Remove` undoes it.
   - WSL2 on Windows 11 22H2 or later can use mirrored networking instead: put
     `networkingMode=mirrored` under `[wsl2]` in `%UserProfile%\.wslconfig`, run
     `wsl --shutdown`, and allow the port in an administrator PowerShell. The Pi
     then uses port 5004.
     ```powershell
     New-NetFirewallHyperVRule -Name WSLTrainingWorker -DisplayName "WSL training worker" -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol TCP -LocalPorts 5004
     ```
4. On the Pi's Training tab, enter the PC's LAN address, the port from step 3, and
   the token. Test connection reports the PC's GPU and torch and ExecuTorch
   versions, and warns when the ExecuTorch version differs from the Pi's.
   Reserving the PC's address in your router keeps this setting valid.

Job files stay on the PC: the extracted bundle, everything the job wrote, and
`worker.log`. They go in `data/worker_jobs/<job_id>/`, or in
`~/.local/share/cat_detection/worker_jobs/` when the project is on a Windows drive
under WSL (`/mnt/c/...`), where thousands of small files unpack and load slowly.
`--jobs-dir` picks another folder (in Docker they are in the `worker-jobs` volume).
At startup the worker keeps the 10 newest job
folders and deletes older ones (`--keep-jobs`, 0 keeps all). Each job's output is
also shown in the worker's terminal as it runs.

**Hugging Face Jobs.**

1. Create an account at huggingface.co, add prepaid credits under Settings >
   Billing, and create an access token with write permission.
2. On the Training tab choose Hugging Face Jobs and paste the token. Leave
   Namespace blank to bill your own account, or enter an organization.
3. Hardware: the default `l4x1` ($0.80/h, 8 CPUs) trained a full model in 12 min
   for $0.16 (measured 2026-11-15). What limits speed is mostly the CPUs, which
   prepare the training images: `t4-small` ($0.40/h, 4 CPUs) took 22 min for about
   the same cost, `t4-medium` 15 min, `a10g-large` 10 min for $0.25, and
   `a10g-small` (4 CPUs) 19 min for $0.31. Docker image blank picks the
   `pytorch/pytorch` CUDA runtime image with the Pi's torch version, and the job
   installs the Pi's ExecuTorch version into it, so the model loads on the Pi; set
   the image explicitly if Test connection reports that no matching image exists.

The job uploads the bundle to a private bucket (`<namespace>/cat-training` by
default), mounts the job's folder in the container, installs the few extra
packages training needs, and writes the results back to the bucket. The Pi
downloads them and deletes the job's files from the bucket. The tab links to the
job's page on huggingface.co while it runs. If the bucket exists but is public,
the job stops before uploading anything.

### Adding a backend

A backend is one module in `remote_training/backends/` that subclasses
`TrainingBackend` (`base.py`): declare its settings with `config_schema()` (the
Training tab builds its form from this), and implement `test_connection`,
`submit` (upload the bundle and start `code/train/run_job.py`), `poll`, `cancel`,
`fetch` (download the `results.tar.gz` that `run_job.py` wrote) and optionally
`cleanup`. Register it in `BACKENDS` in `remote_training/backends/__init__.py`.

### Moving over from the PC training dashboard

Earlier versions had a second dashboard on the PC that labeled and annotated images
inside `versions/<v>/raw_images/`. That work never went back to the Pi. To copy it
over once, run on the PC:

```bash
python scripts/push_labels_to_pi.py --version versions/<v>           # dry run: shows what would change
python scripts/push_labels_to_pi.py --version versions/<v> --apply
```

It moves images the PC labeled out of the Pi's `unlabeled/`, sends bounding boxes
drawn or edited on the PC, and reports images the Pi holds under a different cat
(skipped unless `--prefer-pc`). Images you deleted on the Pi stay deleted; images the
Pi never had are copied only with `--include-missing`. Running it again sends
nothing new.

### Command line

The training scripts also run directly on the PC, without the Pi dashboard:

```bash
source venv_train/bin/activate
V=versions/v1
bash scripts/pull_dataset.sh                       # rsync the Pi's data/raw/
python train/import_captures.py --output-dir $V/raw_images
python train/crop_images.py --input-dir $V/raw_images --output-dir $V/cropped_images --padding 0.2
python train/prepare_classifier_dataset.py --source-dir $V/cropped_images --output-dir $V/classifier_dataset
python train/cross_validate.py --source-dir $V/cropped_images --output-dir $V/cv_results   # optional
python train/train_classifier.py --dataset-dir $V/classifier_dataset --output-dir $V
bash scripts/transfer_model.sh $V/cat_classifier.pte # scp the model to the Pi
```

`train_classifier.py --skip-phase N` skips a phase (1 to 3). Skipping phase 3 also
skips the INT8 export.

## Backups

The Pi dashboard's Backup tab backs up the Pi's data every night, to the PC worker
(Local PC) or a private Hugging Face Storage Bucket.

**What is backed up:** captures and their bounding box sidecars (`data/raw/`,
including `unlabeled/`), `data/trash/`, the classifier and feeding databases,
`models/` (deployed, previous and candidate models), `configs/project.yaml` and
`runtime.yaml`, `logs/`, and training job records. `configs/secrets.yaml` and `.env`
are included only for the Local PC, never for the cloud. Thumbnails and the crop
cache are skipped; they are rebuilt automatically.

**How it works:** each run saves a snapshot, a complete copy of those files as they
were at that moment. Deleted files are absent from later snapshots but stay in older
ones until those expire. File contents are stored once by their SHA-256, so files
that didn't change cost nothing in later snapshots. Snapshots older than the
retention period (default 30 days) are deleted, the newest is always kept, and
stored files that no remaining snapshot uses are removed. Databases are copied with
SQLite's backup API, so the copy is consistent even while the classifier writes.
Runs happen in a low-priority process off the classifier's CPU core.

**Schedule:** every night at the set time (default 03:00). If the Pi or the
destination was off then, the backup runs as soon as it can and retries hourly
until it succeeds. "Back up now" runs one immediately.

**Destinations:**

- **Local PC:** the worker keeps the backups in `data/backups/` in the project on
  the PC (set `BACKUP_DIR` in `.env` to use another folder; the Docker worker mounts
  it). Leave the address and token blank to use the Training tab's Local PC
  settings. `scripts/worker.sh status` shows the number and size of snapshots.
- **Hugging Face:** a private bucket, `<namespace>/cat-backups` by default. Private
  storage counts toward your account's quota (100 GB on a free account; the Pi's
  data is about 1 GB). Leave the token blank to use the Training tab's Hugging Face
  token. A bucket that exists but is public is refused; nothing is uploaded to it.

**Restoring** never touches the live project: `scripts/restore_backup.py` restores
a snapshot into a new or empty folder, checks every file's SHA-256, and keeps the
original modification times. Copy what you need back to the Pi from there.

```bash
# Local PC backups
python scripts/restore_backup.py --source pc --dir data/backups --list
python scripts/restore_backup.py --source pc --dir data/backups --dest ~/restored
# Hugging Face backups (--snapshot ID for an older one; default latest)
HF_TOKEN=hf_... python scripts/restore_backup.py --source hf --bucket you/cat-backups --dest ~/restored
```

**Rebuilding the Pi** (a new SD card): flash 64-bit Raspberry Pi OS with Raspberry
Pi Imager, using the old hostname and user name, Wi-Fi and the Wi-Fi country, and
SSH (public-key login with the training machine's key, or a password; the script
offers `ssh-copy-id`). Then, on the training machine:

```bash
./scripts/restore_pi.sh --from ~/restored     # or a manual copy with repo/, home/, snapshots/
```

It checks the Pi, updates the OS and installs the Hailo runtime, copies the code
from this machine and the data, models, logs and Pi-only settings from the backup,
runs `setup_pi.sh`, reboots when needed, offers to start the dashboard at boot,
and finally compares every restored file with the backup. It never deletes data on the Pi and refuses to mix a backup into
a Pi that already has new images. `--steps` runs only some steps (see
`--help`). Tokens aren't in cloud backups; enter them again on the dashboard.
A new Pi without a backup is set up with `install_pi.sh` (see Quick start).

## How training works

The classifier is torchvision's MobileNetV2 with ImageNet weights. The
backbone is kept and a new linear head, sized to the number of cats, is trained on
top. Training requires at least two cats and runs in four phases.

1. Head warmup (FP32, default 20 epochs). Only the new head trains; the backbone is
   frozen. Learning rate 1e-3 with a linear warmup over `warmup_epochs` (default 5)
   followed by cosine decay.
2. Partial fine-tune (FP32, default 40 epochs). The last three feature stages of the
   backbone (`features[16:]`, two inverted-residual blocks and the final 1x1
   convolution) are unfrozen at 1e-5 while the head continues at 1e-4. Batch-norm
   statistics stay frozen. Mixup (`mixup_alpha`, default 0.2) is applied in this
   phase only. Stochastic weight averaging runs over the final 25% of the phase, and
   the averaged model replaces the checkpoint if its validation accuracy is at least
   as good. If accuracy is low, this is the phase to lengthen.
3. Quantization-aware training (default 10 epochs, on the GPU when there is one).
   The model is captured with `torch.export` and prepared by ExecuTorch's XNNPACK
   quantizer (torchao's PT2E flow): it trains with simulated INT8 quantization
   (per-channel weights) at a fixed 1e-6 learning rate and without augmentation,
   so it adapts to 8-bit rounding. For the last 20% of the phase the quantization
   ranges and the batch-norm statistics are frozen.
4. INT8 export. The best QAT epoch is converted to INT8 and lowered to an
   ExecuTorch program (`.pte`) that runs on XNNPACK, the CPU backend the Pi uses.

Data loading keeps the GPU busy and adapts to the machine it runs on; the job log
says what it chose. The crops are decoded once into memory instead of every epoch
(when they fit in half the available RAM). Loader workers apply the augmentation,
each with its own random stream: up to 8, two fewer than the usable CPUs
(container CPU limits count), and fewer still when `/dev/shm` is too small for
the batches they prepare. The unaugmented sets (validation, and QAT training) are
kept on the GPU when they fit in 40% of its free memory, otherwise in CPU memory
and copied one batch at a time, and are normalized on the GPU with the same values
Albumentations produces.

All phases use AdamW with `weight_decay` 0.005, batch size 32, label smoothing 0.1,
gradient clipping at norm 1.0, and early stopping after `patience` (default 15)
epochs without an improvement in validation accuracy. The best checkpoint of each
phase is selected by validation accuracy.

Cats with fewer images are balanced in one of three ways (`balance_method`):

- `oversample` (default): each epoch uses every real image once, then repeats the
  smaller classes' images until every cat has as many samples as the largest.
  Because augmentation is random, each repeat is a new variant of the photo, so a
  small class effectively gets extra synthetic examples every epoch. Nothing is
  written to disk and validation uses real photos only. Epochs get longer (number
  of cats times the largest class).
- `loss_weights`: each image of a smaller class counts more in the loss, in
  proportion to how much smaller the class is.
- `off`: no balancing.

Augmentation uses Albumentations, applied fresh each time an image is used: a
random resized crop (scale 0.8 to 1.0) is always applied, and horizontal flip,
brightness/contrast, shift-scale-rotate, Gaussian blur, coarse dropout and Gaussian
noise are on by default. Hue/saturation and CLAHE are available and enabled in the
shipped template. Validation applies normalization only.

After export, the ExecuTorch program itself (run with the ExecuTorch runtime, as on
the Pi) scores every validation image, and the `energy_ood_percentile` quantile
(default 0.99) of those energy values becomes the rejection threshold. It is
embedded in the program with the class list, as constant methods, so the Pi needs
no extra configuration for unknown-cat rejection.

Outputs go to the `--output-dir`: `cat_classifier.pte`, `training/results.csv` with
per-epoch loss, accuracy and per-class validation accuracy, `final_metrics.json`, and
the best checkpoint of each phase. Run from the command line, it also overwrites the
local `models/cat_classifier.pte`; a job from the Pi writes only inside the job's
folder. The script ends by evaluating the exported program on the validation set
with the ExecuTorch runtime and printing overall and per-class accuracy.

## Inference details

`deploy/detect.py` wraps hailo-apps' `GStreamerDetectionApp`. The dashboard starts it
with `cd hailo-apps && source setup_env.sh && python deploy/detect.py --enable-preview
--enable-stdin-commands`. To run it manually, use the same two environment steps.
Any extra arguments (for example `--input /dev/video2`) are passed through to
hailo-apps. Settings come from `configs/project.yaml` with `configs/runtime.yaml`
merged on top.

Visits (`deploy/visits.py`): a visit is one animal's stay in the region of interest.
A detection is in the region when its bounding box covers at least
`classifier.roi_overlap_threshold` of the region's area (default 1%). The detector's
track IDs change constantly (in the visit logs only a third of visits kept one ID),
so visits follow positions instead: each frame, a bounding box continues the visit it
overlaps or is nearest to, and the track ID only breaks ties. Two bounding boxes that
overlap heavily (IoU above 0.5, or one at least 80% inside the other) are one animal;
the more confident one is kept. A visit is stable, and is classified, captured and
logged, after `classifier.stability_frames` frames (default 5). It ends once its
animal has been out of the region for `classifier.visit_gap_seconds` (default 0.5; an
older `miss_tolerance` in frames is used when it is missing), and the classifier is
told the time it was last seen. A new visit needs `classifier.roi_overlap_threshold`
of the region, but one in progress continues while its animal touches the region at
all: an animal sitting back from the bowl is often a smaller bounding box, mostly
outside it. The detector also often loses an eating animal for a second or two, so a
visit is held a little longer (`classifier.visit_hold_seconds`, default 2.5): in that
time only a bounding box back in the same place (IoU 0.5 or more with the last one)
continues it, and the live view keeps its bounding box, drawn thin. Anything else that
appears there ends the held visit at once, so one animal never has two visits, and an
animal that walks off and another that walks in still make separate visits. The tracker runs on every frame, also with
identification off.

Several animals are followed at once (up to 8), each with its own name, log row,
images and footer row. A second bounding box on the same animal is merged as a
duplicate, and one that slips through can't be logged under a name the animal
already holds (see "One name per animal at a time" below).

To test the tracker on real visits, record the detector's bounding boxes for up to
15 minutes (no images or names are stored) and replay them on any computer:

```bash
curl -X POST http://<hostname>.local:5003/api/debug/record-detections \
     -H 'Content-Type: application/json' -d '{"seconds": 600}'
# -> logs/detection/frames_<time>.jsonl on the Pi
python scripts/replay_visits.py frames_<time>.jsonl     # lists the visits
```

Feeding the classifier: every stable visit gets a crop of its animal every
`classifier.classify_interval_seconds` (default 1), on a queue to the worker with
the visit's id. When a visit ends, the worker is told its id and the time its animal
was last seen; if the queue is full, that message waits and is sent on a later frame,
so a visit is never left open.

Classifier worker: started before GStreamer initializes and pinned to
`classifier.cpu_core`. It loads the ExecuTorch program (XNNPACK backend, one
thread; about 10 ms per crop on a Pi 5 core), reads the class list and energy
threshold embedded in it (a
`classifier.energy_ood_threshold` setting overrides the embedded value), and applies
ImageNet normalization. Crops arrive on a bounded queue and are dropped when the
CPU falls behind. Each crop gets one forward pass; the energy score and the softmax
probabilities are both read from its logits, and the energy check runs first so a
rejected crop never reaches the vote window. The worker keeps a vote window, a name
and a log row for each visit, and writes its state to
`/dev/shm/cat_detection/classifier_status.json` (in RAM): a `visits` list with one
record per visit in progress (`visit_id`, `prediction`, `votes`, `visit_cat` (its
name), `confirmed_cat` (the vote's current majority), `unknown`, `name_taken`,
`ood_rejected`, `last_crop_rejected`), and the recent `confirmed_visits` as
`[visit_id, name]` pairs. The dashboard polls it twice a second. A visit that gets no crop for 60 s
is ended, in case its end was never reported.

Vote window: a prediction is confirmed when one class holds more than half of
`vote_window_size` votes (6 of 10 by default) and the average confidence of those
votes is at least `confidence_threshold`. Rejected crops do not vote. "Unknown" is
reported after half a window of consecutive rejections. The status file's `unknown`
flag says the model has given up on the current visit (that rejection, or a full
window of crops with no winner); it stays set until the visit ends or a name is
confirmed, and the dashboard asks "Who is this?" only then. A visit already named
keeps its name when later crops are rejected.

Names are checked against each other:

- **One name per animal at a time.** A name held by a visit seen at the same time is
  not given to a second visit: that one stays unidentified (`name_taken`), is not
  logged, and its images are saved as Unlabeled. It is not given its second-best
  name, which would log a visit for an animal that wasn't there. If the holder
  leaves and its vote still stands, it is named then. A holder that hasn't been seen
  since the second visit began is the same animal, lost and found again by the
  tracker, and the second visit continues its row.
- **Split visits are joined by name.** A visit named as an animal whose previous
  visit ended less than `classifier.visit_rejoin_seconds` earlier (default 5; 0
  turns it off) continues that log row instead of starting a new one, so a moment
  the detector loses the animal doesn't split one meal into two. Waiting longer
  before ending a visit would also join a different animal arriving right after
  (in the visit logs that happened about once for every eight same-animal splits).
- **A log row never holds two animals.** When a named visit's vote confirms another
  name (6 of 10 votes, so a few odd frames change nothing), its row is closed at the
  time the other name took over (the first of its votes from which on it holds two
  thirds), and the other name's row starts then. When two animals swap places and
  both votes have moved, the visits swap rows and nothing is split. Each row counts
  only the crops that agree with its name.

Event log: `classifier_log.db`, table `classifier_events`, with `cat_name`,
`start_time`, `end_time` (UTC), `duration_seconds`, `confidence_avg` and
`frame_count`. The detector timestamps the first and last frame of each visit at
the bowl, so `start_time` is when the cat arrived, not when the vote confirmed it
(at least several seconds later). The row is written once the identity is
confirmed and closed when the cat leaves. When identification is switched off or
detect.py stops during a visit, the visit is not logged (a joined row goes back to
its earlier end), and rows left open by a crash are cleaned up the same way at the
next start.

Detection-triggered capture: when enabled, an image is saved for each stable visit
in the region, at most once per `min_interval_seconds` per animal. With two animals
in view the same frame is saved twice, once for each, under each one's own name.
Labels listed in `unlabeled_classes` (`cat` for the stock model) are named by the
classifier; other labels keep the detector's label and are throttled per label.

Their name comes from the classifier's status file. Besides what the dashboard
shows, it records for each visit in progress its name, its vote's majority and
whether its latest crop was rejected, and the recent visits the classifier named
together with their names. Visits are the visit tracker's, the same ones the event
log records, and each image is named from its own visit.

- The current visit is confirmed: saved under that cat's name.
- The latest crop was rejected by the energy check, the visit's name is held by
  another animal in view, or the vote majority has moved to a different cat than
  the one the visit was confirmed as: saved under
  `unlabeled/` and left there for review. Rejection applies from the first
  rejected crop, before the dashboard shows Unknown.
- No decision yet for this visit: saved under `unlabeled/` and registered with the
  visit. When the visit is confirmed, these images and their sidecars are moved to
  the cat's folder and renamed `<cat>_<UTC timestamp>.jpg`, with a new line in
  `capture_log.csv`. A visit confirmed on its last crop, after the cat has gone,
  still counts. With `save_which: identified`, they are deleted instead if the visit
  is not confirmed within 30 s of its last frame at the bowl, or when capture is
  switched off or detect.py stops. With `save_which: unidentified`, it is the other
  way round: images of a visit that gets confirmed are deleted, and named images are
  never saved.

While detection capture is off, nothing is saved, renamed or deleted.

Each image gets a `.json` sidecar with the timestamp, image size, `visit_id`, the
bounding box of the animal it was saved for under `detections` (`label`,
`confidence`, and `bbox_norm` as `[xmin, ymin, w, h]` in the range 0 to 1; training
and the Label tab use it), and the other bounding boxes in the region under
`other_detections`, plus a line in `data/raw/capture_log.csv`. Images saved before
this change may list several bounding boxes under `detections`; the most confident
one is used, as before (the Label tab's Swap picks another). A copy made by naming
the other cat on the Label tab has `copied_from`; bounding boxes marked "Not another
cat" are kept under `dismissed_detections`. Files are named
`<label>_<UTC timestamp>.jpg`.

Feeding tracker (`feeding.*`): an earlier session tracker driven only by detector
labels. It logs a session only when the detector itself outputs one of the configured
cat names, which requires a custom HEF trained on them. With the stock COCO model,
per-cat visit logging comes from the classifier event log described above, which is
what the dashboard displays.

## Configuration reference

All settings live in `configs/project.yaml` (gitignored; copy
`configs/project.yaml.example`). The Pi dashboard writes the settings it changes to
`configs/runtime.yaml`, which overrides `project.yaml` on the Pi and is not synced.
The table lists the template's value; where the code uses a different fallback when
a key is omitted, it is noted.

| Key | Template value | Description |
|-----|----------------|-------------|
| `cats` | `[Cat1, Cat2, Cat3]` | Names of the individual cats to recognize. Required. Used as folder names, labels and dashboard buttons. Training needs at least two. |
| **Camera** | | |
| `camera.device` | `/dev/video0` | Passed to hailo-apps as `--input`. |
| `camera.width` / `height` | 1920 / 1080 | The camera's frame size. Used to convert normalized bounding boxes to pixels for the bowl-region test, so it must match the real frame size. |
| `camera.mirror` | false | Mirror the picture left to right. hailo-apps mirrors camera input by default; this project turns that off so the picture matches the room. The bowl region is in picture coordinates, so draw it again after changing this. |
| **Collection** | | |
| `collection.output_dir` | `data/raw` | Root of captured images on the Pi, used for review and counts. Required. |
| `collection.min_images_per_cat` | 300 | Per-cat target shown by the dashboard's progress bars. |
| `collection.auto_capture_interval_sec` | 3 | Seconds between images while a visit is named ("Who is this?" on the Capture tab). |
| **Web UI** | | |
| `web_ui.host` / `port` | `0.0.0.0` / 5003 | Pi dashboard bind address and port. Required. |
| `web_ui.local_name` | blank | With the boot service, the Pi also answers to `<local_name>.local`. Blank: only its hostname. Run `scripts/install_service.sh` again after changing it. |
| `web_ui.preview_width` / `height` | 960 / 540 | Preview frame size. |
| **Deployment** | | |
| `deployment.hailo_apps_dir` | `./hailo-apps` | hailo-apps checkout, relative to the project root. |
| `deployment.hef_path` | yolov11m (`/usr/local/hailo/resources/models/hailo10h/yolov11m.hef`, downloaded by `setup_pi.sh`) | Detector HEF. Empty, or a missing file, uses hailo-apps' default detector for the board (yolov8m). |
| `deployment.labels_json` | `""` | Label file for a custom HEF (hailo-apps format; see `deploy/coco_labels.json`). |
| `deployment.track_all` | true | Track every class, not only class 0. |
| `deployment.tracking_objects` | not in template; code default `[cat]` | Detector labels to keep. Everything else is dropped before the gate. |
| `deployment.preview_fps` | 15 (code fallback 10) | Preview write rate. Frames go to `/dev/shm/cat_detection/` (RAM). |
| `deployment.preview_jpeg_quality` | not in template; code default 70 | Preview JPEG quality. |
| **Classifier (Stage 2)** | | |
| `classifier.enabled` | false | Run the identity classifier. |
| `classifier.model_path` | `models/cat_classifier.pte` | ExecuTorch model the classifier runs. |
| `classifier.bowl_roi` | `[760, 390, 1160, 790]` (code fallback: full frame) | Region of interest `[x_min, y_min, x_max, y_max]` in frame pixels (the key keeps its old name). Set it by dragging in the dashboard. |
| `classifier.roi_overlap_threshold` | 0.01 | Fraction of the region of interest a bounding box must cover to start a visit (one in progress continues while it touches the region). |
| `classifier.stability_frames` | 5 | Frames in the region before a visit is classified (also gates detection capture). |
| `classifier.visit_gap_seconds` | 0.5 | Seconds out of the region that end a visit. |
| `classifier.visit_hold_seconds` | 2.5 | Seconds a visit waits for its animal back in the same place (0: off). |
| `classifier.miss_tolerance` | not in template | Older form of the same, in frames; used only when `visit_gap_seconds` is missing. |
| `classifier.visit_rejoin_seconds` | 5 | A visit of an animal whose last visit ended this recently continues its log row (0: off). |
| `classifier.classify_interval_seconds` | 1.0 | Minimum time between crops sent to the classifier. |
| `classifier.crop_padding` | 0.0 (code fallback 0.2) | Padding around the bounding box as a fraction of its size, for live crops and the Crop step. |
| `classifier.vote_window_size` | 10 | Votes in the rolling window. |
| `classifier.confidence_threshold` | 0.5 (code fallback 0.85) | Minimum average confidence to confirm. |
| `classifier.energy_ood_enabled` | not in template; code default true | Reject crops above the energy threshold. |
| `classifier.energy_ood_threshold` | not in template; default from the model | Override the embedded threshold. |
| `classifier.db_path` | `data/classifier_log.db` | Identified-visit log. |
| `classifier.cpu_core` | 3 | Core the classifier process is pinned to. |
| **Detection capture** | | |
| `detection_capture.enabled` | false | Save stable in-region detections automatically. |
| `detection_capture.output_dir` | `data/raw` | Where captures go (also used for manual captures). |
| `detection_capture.unlabeled_classes` | `[cat]` (code fallback `[]`) | Detector labels saved as `unlabeled/`, or under the classifier's confirmed name. |
| `detection_capture.save_which` | `all` | `all`, `identified` or `unidentified` ("Which to save"). Replaces `save_labeled_only` (still read: true means `identified`). |
| `detection_capture.save_labeled_only` | false | Older form of `save_which: identified`: keep only named captures. Images waiting for the visit to be confirmed are kept until it is and deleted if it never is. |
| `detection_capture.min_interval_seconds` | 15 | Minimum seconds between saves. `unlabeled_classes` labels share one interval; other labels each have their own. |
| `detection_capture.max_captures_per_session` | 0 | Cap per saved label per run; 0 is unlimited. |
| `detection_capture.jpeg_quality` | 95 | JPEG quality. |
| `detection_capture.csv_logging` | true | Append to `capture_log.csv`. |
| **Feeding tracker** (see the note above) | | |
| `feeding.enabled` | false | Detector-label session tracking. |
| `feeding.db_path` | `data/feeding_log.db` | Session database. |
| `feeding.cooldown_seconds` | 30 | Seconds without detection before a session ends. |
| `feeding.min_detection_frames` | 3 | Frames before a session starts. |
| `feeding.log_interval_seconds` | 60 | Console status interval. |
| **Review** | | |
| `label_review.trash_dir` | `data/trash` | Where deleted captures are moved. |
| **Classifier training** | | |
| `classifier_training.phase1_epochs` | 20 | Head warmup epochs. |
| `classifier_training.phase2_epochs` | 40 | Fine-tune epochs. |
| `classifier_training.phase3_epochs` | 20 (code fallback 10) | QAT epochs. |
| `classifier_training.phase1_lr` | 0.001 | Phase 1 learning rate. |
| `classifier_training.phase2_backbone_lr` | 1e-5 | Phase 2 backbone learning rate. |
| `classifier_training.phase2_head_lr` | 1e-4 | Phase 2 head learning rate. |
| `classifier_training.warmup_epochs` | 5 | Linear warmup epochs in phase 1. |
| `classifier_training.weight_decay` | 0.005 | AdamW weight decay. |
| `classifier_training.batch_size` | 32 | Batch size. |
| `classifier_training.label_smoothing` | 0.1 | Cross-entropy label smoothing. |
| `classifier_training.gradient_clip_norm` | 1.0 | Gradient-norm clipping. |
| `classifier_training.mixup_alpha` | 0.2 | Mixup strength (phase 2). |
| `classifier_training.balance_method` | `oversample` | `oversample`, `loss_weights` or `off` (see How training works). Older configs without it use `balance_classes`: `false` means `off`, anything else `oversample`. |
| `classifier_training.patience` | 15 | Early-stopping patience, per phase. |
| `classifier_training.session_gap_minutes` | 5 | Gap that starts a new session for the train/val split, the test set and CV folds. |
| `classifier_training.test_frac` | 0.15 | Share of capture sessions kept out of every training as the [test set](#the-test-set). Only sessions not assigned yet are affected by a change. |
| `classifier_training.cv_folds` | 5 | Default folds for the Training tab's cross-validation. |
| `classifier_training.energy_ood_percentile` | not in template; code default 0.99 | Validation-energy quantile used as the unknown-cat threshold. |
| `classifier_training.augmentation.*` | see template | Switches and limits for each augmentation: `horizontal_flip`, `brightness_contrast`, `brightness_limit`, `contrast_limit`, `shift_scale_rotate`, `rotate_limit`, `gaussian_blur`, `gaussian_noise`, `coarse_dropout`, `hue_saturation`, `clahe`. |
| **Training from the Pi** | | Set from the Pi dashboard's Training tab, which writes `runtime.yaml` (the `classifier_training` values above too). Tokens are kept in `configs/secrets.yaml`. |
| `training_backend.backend` | `local_pc` | Where jobs run: `local_pc` or `hf_jobs`. |
| `training_backend.min_images_per_cat` | 30 | Labeled images with bounding boxes each cat needs before a job can start. |
| `training_backend.local_pc.host` / `port` | `''` / 5004 | Address of the PC running `train_worker.py`. |
| `training_backend.hf_jobs.namespace` | `''` | HF user or organization that runs and pays for jobs; blank uses the token's user. |
| `training_backend.hf_jobs.flavor` | `l4x1` | HF Jobs hardware. |
| `training_backend.hf_jobs.timeout` | `2h` | Job time limit. |
| `training_backend.hf_jobs.image` | `''` | Docker image; blank picks `pytorch/pytorch` with the Pi's torch version. Jobs install the Pi's ExecuTorch version into it. |
| `training_backend.hf_jobs.bucket` | `''` | Private bucket for moving files; blank uses `<namespace>/cat-training`. |
| **Automatic retraining** | | Set from the Training tab, which writes `runtime.yaml`. See [Automatic retraining](#automatic-retraining). |
| `auto_retrain.enabled` | false | Retrain every night. |
| `auto_retrain.time` | `02:00` | Local time of the nightly check. |
| `auto_retrain.min_new_images` | 25 | New confirmed images (outside the test set) since the last training needed to train. |
| `auto_retrain.min_test_per_cat` | 20 | Confirmed test images each cat needs before a model is deployed automatically. |
| **Backups** | | Set from the Pi dashboard's Backup tab, which writes `runtime.yaml`. Tokens are kept in `configs/secrets.yaml`. |
| `backup.destination` | `off` | `off`, `local_pc` or `hf`. |
| `backup.time` | `03:00` | Local time of the nightly backup. |
| `backup.keep_days` | 30 | Snapshots older than this are deleted (the newest is always kept). |
| `backup.local_pc.host` / `port` | `''` | The PC worker; blank uses `training_backend.local_pc`. |
| `backup.hf.namespace` / `bucket` | `''` | Blank uses the token's user and `<namespace>/cat-backups`. |
| **Logging** | | |
| `logging.keep_days` | 90 | Detection logs (`logs/detection/`) older than this are deleted when the pipeline starts. 0 keeps them all. |

Keys in the template that nothing reads: `camera.fps`, `camera.format`,
`collection.images_per_session`, `collection.capture_interval_ms`,
`collection.jpeg_quality`, `deployment.detection_threshold`, `deployment.hw_arch`,
`deployment.filter_classes`, `detection_capture.filter_labels`, `label_review.host`,
`label_review.port` and `classifier_training.optimizer` (AdamW is always used).

## Project structure

```
Purrceptron/
├── pi_dashboard.py                 # Pi web dashboard: capture, review, annotate, training (port 5003)
├── train_worker.py                 # Headless worker on the PC for the Local PC backend (port 5004)
├── compose.worker.yaml             # Runs train_worker.py in Docker with the GPU
├── docker/worker.Dockerfile        # Worker image: pytorch/pytorch base + requirements-training.txt
├── templates/
│   └── dashboard.html              # Pi dashboard UI
├── static/
│   ├── css/theme.css               # Dashboard theme (colors, layout, image browser)
│   └── js/chart.umd.min.js         # Chart.js, served locally for the training charts
├── configs/
│   └── project.yaml.example        # Configuration template (copy to project.yaml)
├── docs/                           # future_work.md (look-alike cats, Hailo, CLIP); frigate.md
├── deploy/                         # Runs on the Pi
│   ├── detect.py                   # hailo-apps GStreamer pipeline, gate, capture, stdin commands
│   ├── cat_classifier.py           # Classifier worker process: INT8 MobileNetV2, energy check, voting, event log
│   ├── visits.py                   # Visits: each animal in the region, followed by position
│   ├── detection_capturer.py       # Frame extraction and asynchronous capture with sidecars
│   ├── feeding_tracker.py          # Detector-label session tracker
│   └── coco_labels.json            # COCO label list in hailo-apps format, for custom HEFs
├── collect/                        # Pi dashboard helpers
│   ├── label_review.py             # Review queue, thumbnails, relabel and delete
│   ├── visit_naming.py             # Capture tab footer rows and naming visits ("Who is this?")
│   ├── grouping.py                 # Group crops by look: k-means, suggestions, flags (numpy)
│   ├── group_labeling.py           # Label tab "group by cat" popup: pools, groups, crop previews
│   ├── multi_cat.py                # Label tab: other cats in a picture (name, swap, dismiss)
│   ├── export.py                   # Standalone dataset archive export (CLI)
│   └── capture.py                  # Legacy standalone capture app, not used by the dashboard
├── remote_training/                # Training jobs sent from the Pi (Training tab)
│   ├── manager.py                  # Job lifecycle on the Pi: package, submit, poll, fetch, finish, deploy
│   ├── bundle.py                   # Pack a job: crops (train, cross-validation, describe) or images (auto-detect)
│   ├── embeddings.py               # The Pi's store of crop embeddings (data/embeddings/)
│   ├── settings.py                 # Training settings the Training tab edits
│   ├── metrics.py                  # results.csv to chart data
│   ├── validate_model.py           # Load-test a returned model with the Pi's ExecuTorch runtime
│   ├── worker.py                   # Job and backup API served by train_worker.py
│   ├── backends/                   # base.py interface, local_pc.py, hf_jobs.py
│   └── backup/                     # Nightly snapshots: format, store, core, destinations, manager
├── train/                          # Runs on the training machine
│   ├── run_job.py                  # Entry point every backend runs from a job bundle
│   ├── auto_detect.py              # Cat bounding boxes for images without one (Faster R-CNN)
│   ├── embed_crops.py              # Describe crops with DINOv2 for grouping by cat
│   ├── import_captures.py          # Copy data/raw/ into a version (command-line path)
│   ├── crop_images.py              # Crop detections using bbox sidecars
│   ├── prepare_classifier_dataset.py  # Session-aware train/val split
│   ├── train_classifier.py         # Four-phase MobileNetV2 training and ExecuTorch INT8 export
│   └── cross_validate.py           # Session-aware stratified k-fold
├── scripts/
│   ├── install_pi.sh               # Set up a freshly flashed Pi (runs on the PC, over SSH)
│   ├── update_pi.sh                # Push code changes to a set-up Pi and restart the dashboard
│   ├── setup_pi.sh                 # Pi setup: hailo-apps, Python deps, system settings
│   ├── install_service.sh          # Start the dashboard at boot, on port 80 too (on the Pi)
│   ├── publish_local_name.sh       # Announces web_ui.local_name (run by its service)
│   ├── restore_backup.py           # Restore a backup snapshot into a new folder
│   ├── restore_pi.sh               # Rebuild a Pi on a new card from a backup (runs on the PC)
│   ├── setup_training.sh           # Training venv and GPU check (Linux / WSL2)
│   ├── windows_port_forward.ps1    # One-time: let the Pi reach a worker inside WSL
│   ├── worker.sh                   # Start, watch and stop the Docker worker
│   ├── sync_to_pi.sh               # rsync the project to the Pi (.syncignore applies)
│   ├── pull_dataset.sh             # rsync data/raw/ from the Pi (command-line path)
│   ├── transfer_model.sh           # scp a model to the Pi (command-line path)
│   ├── push_labels_to_pi.py        # One-time: copy labels from an old PC version to the Pi
│   ├── replay_visits.py            # Replay a detections recording through the visit tracker
│   ├── _pi_remote.sh               # Shared steps of install_pi.sh and restore_pi.sh
│   └── _common.sh                  # Shared helpers (.env loading, Pi address lookup)
├── utils/
│   ├── config.py                   # Config loading, runtime.yaml merge, path resolution, cat colors
│   ├── secrets.py                  # configs/secrets.yaml store for backend tokens
│   ├── sidecars.py                 # Bounding-box sidecar read/write, edit backup and restore
│   ├── display.py                  # Colored console output
│   ├── runtime_paths.py            # Often-rewritten files kept in RAM (/dev/shm)
│   └── thumbnails.py               # Cached thumbnails for the dashboard's image browsers
├── tests/                          # pytest, on the PC: venv_train/bin/python -m pytest tests -q
├── requirements-pi.txt
├── requirements-training.txt
├── requirements-scripts.txt
└── requirements-dev.txt            # pytest
```

Runtime directories (gitignored): `data/` (captures, trash and job state on the Pi;
`data/worker_jobs/` on the PC), `versions/` (command-line training rounds), `models/`
(deployed model and validated candidates), `logs/`, `hailo-apps/`, `venv_train/`.

## Troubleshooting

"Hailo libraries not available": the detector has to run from the hailo-apps
environment (`cd hailo-apps && source setup_env.sh`). The dashboard does this
itself, so the error usually means `setup_pi.sh` has not been run or
`deployment.hailo_apps_dir` points to the wrong place.

Camera not found: run `ls /dev/video*` and set `camera.device` in
`configs/project.yaml`, or pass `--input /dev/videoN` to `detect.py`. `lsusb` should
list the camera.

Preview is slow: the preview rate is limited by `deployment.preview_fps` and by the
load on the Pi. It is independent of the detector's frame rate. Reducing
`web_ui.preview_width` and `height` helps.

Classifier shows "No model found" or never activates: the model must be at
`models/cat_classifier.pte` on the Pi (the Deploy step copies it there), and
"Identify cats" on the Capture tab must be on. The classifier only
runs for detections inside the region of interest, so check it with "Show" and
lower `roi_overlap_threshold` if detections rarely qualify.

Identity flips, or takes too long to confirm: raise `vote_window_size` for steadier
results, or lower `confidence_threshold` to confirm sooner. Confirmation needs a
majority of the whole window, so 10 votes at one crop per second takes about
5 seconds (6 agreeing votes, 5 intervals apart).

Classifier error "is not an ExecuTorch model": `classifier.model_path` still points
to an older TorchScript `.pt` file. Set it to `models/cat_classifier.pte` in
`configs/project.yaml` and deploy a model from the Training tab.

Everything shows as Unknown: the energy threshold was calibrated on your validation
images, and lighting very different from the training data raises energy scores.
Add images from those conditions and retrain, raise
`classifier.energy_ood_threshold`, or set `energy_ood_enabled: false`.

Wrong cat identified: check per-cat accuracy in the Training tab's Model in use card
and curves, and run "Check how reliable training is". Collect more images of the weak cat in varied lighting and retrain,
lengthening phase 2 first.

Images "without bounding box" on the Training tab: they cannot be cropped. Give them
one on the Label tab ("Auto-detect missing bounding boxes" does them in one job).

Dashboard not reachable: the dashboard binds to all interfaces. Check the Pi's
firewall for port 5003, and use the IP address if `.local` names do not resolve.
If it runs as a service, `systemctl status cat-dashboard` and
`tail -50 logs/pi_dashboard.out` on the Pi show why it stopped.

`Could not resolve hostname raspberrypi.local` from WSL: WSL often can't look up
`.local` names even when Windows can. `install_pi.sh`, `restore_pi.sh` and
`sync_to_pi.sh` look the name up once (asking Windows if needed) and use the
address; for other commands, use the Pi's IP address.

## Known limitations

- The dashboard has no authentication: anyone on the network can start jobs or
  deploy a model. Run it on a trusted network only. Tokens are never sent back to
  the browser.
- The feeding tracker only works with a custom HEF that outputs the configured cat names.
- The Pi's ExecuTorch runtime and the training side's ExecuTorch must be the same
  version (pinned in `requirements-training.txt` and `scripts/setup_pi.sh`); Test
  connection warns when they differ. The project stays on ExecuTorch 1.1.0:
  ExecuTorch 1.6 needs torch 2.15, whose CUDA 13.2/13.4 runtime crashes under WSL2
  (an open NVIDIA bug, also with current drivers), and in a 5-fold comparison on
  the same data 1.5.1 and 1.6 gave the same accuracy and training time as 1.1.0.
- Prepare produces train and validation splits only. There is no held-out test set.
- Several animals at once has been tested with recorded two-cat frames and simulated
  visits, not yet with two cats at the bowl live. When two animals overlap heavily,
  the crop of one contains part of the other. When they swap places, images taken
  until both votes have moved (about 6 seconds) are saved as Unlabeled.
- Run from the command line, `train_classifier.py` overwrites the local
  `models/cat_classifier.pte` as well as the version's copy.
- The classifier has only been tested on cats that are easy to tell apart. With two
  look-alike cats the vote window would stall rather than misidentify, so visits
  would go unlogged. What would help, and in what order, is written up in
  [docs/future_work.md](docs/future_work.md).

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to submit a pull request and the terms that apply to contributions.

## License

This project is source-available under the [Purrceptron Source-Available License 1.0](LICENSE.md):

- **Allowed:** using the software for noncommercial purposes, and changing it privately for your own setup.
- **Allowed:** forking the repository solely to contribute changes back through pull requests (see [CONTRIBUTING.md](CONTRIBUTING.md)).
- **Not allowed:** redistributing the software, publishing modified versions, or maintaining a fork as a separate project.
- **Not allowed:** using the software, or any part of it, as training, evaluation, or retrieval data for any AI or machine learning model, giving it to an AI service whose provider is allowed to train on it, or text and data mining. All such rights are reserved. AI coding assistants are fine if their terms don't let the provider train on your input.
- **Not allowed:** commercial use without a separate license from the author.
- **Trained models:** any model you train with the software may be used only by you, for noncommercial purposes. You may not share, sell, or commercially use it.

Third-party components are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
