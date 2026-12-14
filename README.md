# Air-Writing for Arabic Numerals

So this project takes in raw phone sensor data and tries to figure out which digit (0 to 9) someone drew in the air while holding the phone. The data is collected with the app [Sensor Logger](https://apps.apple.com/us/app/sensor-logger/id1531582925), which records the gyroscope, accelerometer, barometer, compass, orientation and gravity sensors. In each recording we hold the phone and physically draw out the digits 0 to 9 in order, with a 2 to 3 second pause (little phone movement) and a slight adjustment back to "center" in between digits.

<p align="center">
  <img src="docs/images/2026-12-13_02-04-32_trajectories.png" alt="The ten digits of one recording, reconstructed from the phone's accelerometer and orientation" width="800">
</p>

The figure above shows the ten digits from one recording, reconstructed only from the sensor data with the baseline pipeline in this repo. The green dot is where the stroke starts and the red x is where it ends.

## Goals

There are three things we want to learn, and each one builds on the one before it.

1. **Segmentation.** We are collecting long continuous signals, and we want to partition them into useful data (the digits) and noise (the pauses). The obvious challenge is categorically removing the gesture that corresponds to the reset to center. It is unclear where that adjustment sits in between the segments of useful signal: sometimes it is its own separate movement, and sometimes it runs straight into the start or end of a digit. If the adjustment signal is incorporated into our training data, we could be misdirecting the model, so this data cleanup problem is quite important.

2. **Trajectory tracking.** The trajectory is what actually describes a numeral. If we can project the motion onto a 2D plane, we can easily train an image-based model to recognize the drawn numeral. Moreover, this is an important visualization capability, because it lets us as researchers tune the segmentation hyperparameters until the segments we capture correspond to visually verified drawn trajectories.

3. **Generation.** As a natural extension of classification, we would like to see a model that can generate the trajectory of a requested digit.

## Where things stand

Everything below is a baseline so we have something end to end to improve on, not a finished answer.

| Step | Baseline | Result on our 30 recordings |
| --- | --- | --- |
| Segmentation | Hysteresis threshold on motion energy, then a path-length rule to drop resets | Exactly 10 digits found in 19 of 30 recordings (19 of the 20 recorded on Dec 13) |
| Trajectory | Rotate acceleration into the world frame, double integrate, project onto the writing plane | Digits are clearly readable (see the figure above) |
| Classification | Small convolutional neural network (CNN) on 28 x 28 drawings | 57.5% validation accuracy on 4 held-out recordings (chance is 10%) |
| Generation | Conditional variational autoencoder (CVAE) over trajectories | Trains and samples; the classifier only recognizes 33% of the samples so far |

Two things are worth knowing about the data right now:

- The 10 recordings from Dec 11 (`recording_*`) mostly come out with 8 or 9 digits. In the plot below, the "0" at the start is small enough that it gets dropped as a reset, and the recording ends almost immediately after the "9", so the "9" never settles into a pause. The Dec 13 recordings have a still lead-in and lead-out and behave much better, so it is probably worth recording that way from now on.
- The reconstructed digits still carry small hooks at the start and end of the stroke (look at the tail of the "2" and the start of the "3" above). Those hooks are the reset problem from goal 1 showing up inside a segment, and the current baseline does not remove them.

<p align="center">
  <img src="docs/images/recording_2-2026-12-11_20-38-25_segments.png" alt="Segmentation of a Dec 11 recording: green is kept as a digit, red is dropped as a reset" width="800">
</p>

## Getting started

### Prerequisites

You need [uv](https://docs.astral.sh/uv/) installed, which manages the Python version and the packages for us.

    curl -LsSf https://astral.sh/uv/install.sh | sh

### Setup

Clone this repository and create the environment. This installs Python 3.12 and every package listed in `pyproject.toml`, at the exact versions pinned in `uv.lock`, into a local `.venv` folder.

    git clone https://github.com/kevinshan0/Air-Writing.git
    cd Air-Writing
    uv sync

Run the tests to make sure everything works:

    uv run pytest

Important: always run things with `uv run` (or activate `.venv` first), so everyone is using the same package versions. To add a package, use `uv add <package>` and commit the updated `pyproject.toml` and `uv.lock`.

### The workflow

    # 1. Look at one recording: where the cuts are, and what each digit looks like
    uv run python scripts/inspect_recording.py data/raw/2026-12-13_02-04-32.zip

    # 2. Segment every recording into labelled digits -> data/processed/dataset.npz
    uv run python scripts/build_dataset.py

    # 3. Train the classifier
    uv run python scripts/train_classifier.py

    # 4. Train the generator, and score its samples with the classifier
    uv run python scripts/train_generator.py --classifier checkpoints/classifier.pt

Step 1 writes two figures to `figures/`: `<name>_segments.png` (the raw signal with the kept digits in green and the dropped resets in red) and `<name>_trajectories.png` (each kept segment drawn as a 2D trajectory). This is the loop to use when tuning the segmentation. Change a value, rerun, and check whether the trajectories look like the digits they are supposed to be.

All hyperparameters live in `configs/default.yaml`. When tuning, copy it to your own file (for example `configs/kevin.yaml`), keep only the values you change, and pass it with `--config configs/kevin.yaml`. That way the shared defaults only change when we agree they should.

## Data

### Recording a new session

1. In Sensor Logger, turn on the Accelerometer, Gyroscope, Gravity, Orientation, Barometer and Compass sensors (100 Hz is what we have used so far).
2. Start recording and hold the phone still for about 2 seconds.
3. Draw 0 through 9 in order, with a 2 to 3 second pause after each digit and the small adjustment back to center before the next one.
4. Hold the phone still for about 2 seconds after the 9 before stopping.
5. Export the recording as a zipped CSV and drop the `.zip` into `data/raw/`. There is no need to unzip it.

The raw `.zip` exports are committed to the repo so everyone has the same recordings. Anything derived from them (`data/processed/`, `figures/`, `checkpoints/`) is rebuilt locally and is ignored by git.

### What is inside an export

Each `.zip` has one CSV per sensor. Every CSV has a `time` column (nanoseconds since the Unix epoch) and a `seconds_elapsed` column, followed by the sensor values.

| File | Columns | Meaning |
| --- | --- | --- |
| `Accelerometer.csv` | `x, y, z` | Linear acceleration with gravity removed (m/s²), in the phone's own axes |
| `Gyroscope.csv` | `x, y, z` | Angular velocity (rad/s), in the phone's own axes |
| `Gravity.csv` | `x, y, z` | Gravity vector (m/s²), in the phone's own axes |
| `Orientation.csv` | `qw, qx, qy, qz, roll, pitch, yaw` | Phone orientation as a quaternion and as angles |
| `Compass.csv` | `magneticBearing` | Heading in degrees |
| `Barometer.csv` | `pressure, relativeAltitude` | Air pressure (about 1 Hz, so not much use for strokes) |

Each sensor runs on its own clock, so `airwriting.io.load_recording` interpolates them all onto one shared 100 Hz grid.

## How the baseline works

### Segmentation (`src/airwriting/segmentation.py`)

First we compute a motion energy signal, which is the moving root mean square of the linear acceleration magnitude over a short window of $w$ samples:

$$E[n] = \sqrt{\frac{1}{w} \sum_{k=n-w/2}^{n+w/2} \lVert \mathbf{a}[k] \rVert^2}$$

The noise floor $E_0$ is a low percentile of $E$, which works because the pauses take up a large share of every recording. A motion starts once $E$ rises above $6E_0$ and ends once it falls back below $3E_0$ (two thresholds, so a stroke is not chopped up by small dips). Motions that are too short are dropped and motions that are too close together are merged.

Then, to deal with the reset, every motion is split again at any dip below a stricter threshold ($4.5E_0$), giving sub-motions. A sub-motion whose path $\int \lVert \mathbf{a} \rVert \, dt$ is less than 35% of a typical digit's is labelled a reset and thrown away. This is the part that most needs work. A second rule (`toward_center`) labels a sub-motion as a reset if it brings the phone back to where it started, but it currently relies on the gyroscope and does worse on our data.

### Trajectory (`src/airwriting/trajectory.py`)

Our first idea was to treat the phone like a laser pointer and integrate the gyroscope, but on our data that does not look like anything, because we draw with the whole arm and not just the wrist. What works is the following.

1. Rotate the phone's linear acceleration $\mathbf{a}_{\text{phone}}$ into a fixed world frame using the orientation quaternion $q$, so that $\mathbf{a}_{\text{world}} = R(q)\,\mathbf{a}_{\text{phone}}$, with $+z$ pointing straight up. (Sensor Logger's iOS quaternion needs $q_x$ and $q_z$ negated before scipy reads it. With that fix, the gravity sensor maps to a constant $(0, 0, 9.81)$, and there is a test that checks this.)
2. Integrate twice, forcing the velocity to be zero at both ends of the stroke, since every digit starts and ends in a pause. If $\tilde{\mathbf{v}}(t) = \int_{t_0}^{t} \mathbf{a}_{\text{world}}\,d\tau$, then
   $$\mathbf{v}(t) = \tilde{\mathbf{v}}(t) - \frac{t - t_0}{t_1 - t_0}\,\tilde{\mathbf{v}}(t_1), \qquad \mathbf{p}(t) = \int_{t_0}^{t} \mathbf{v}(\tau)\,d\tau.$$
   This removes most of the drift that normally makes double integration useless.
3. Fit the vertical plane the person was writing on. We take the horizontal parts of all ten strokes in a recording and find the direction $\hat{\mathbf{x}}$ along which they spread the most (the first principal component). The 2D trajectory is then $\big(\mathbf{p} \cdot \hat{\mathbf{x}},\ \mathbf{p} \cdot \hat{\mathbf{z}}\big)$. The sign of $\hat{\mathbf{x}}$ is chosen using the direction the top of the phone points, so the digits are not mirrored.

The trajectory is then normalized, resampled to 64 points evenly spaced along the path, and drawn into a 28 x 28 image (`rasterize`), the same size as the MNIST handwritten digits dataset.

### Models (`src/airwriting/models/`)

- `DigitCNN` is a two-layer CNN on the 28 x 28 drawings.
- `TrajectoryCVAE` encodes a 64-point trajectory together with its label into an 8-dimensional latent vector, and decodes a latent vector and a label back into a trajectory. To generate a "7", we sample the latent vector from a standard normal distribution and decode it with the label 7.

The train/validation split is always by recording and never by individual digit, so the model never sees the same session in both sets.

## Repository map

```
configs/default.yaml        every hyperparameter (segmentation, trajectory, training)
data/raw/                   Sensor Logger .zip exports (committed)
data/processed/             dataset.npz built by scripts/build_dataset.py (local only)
docs/images/                figures used in this README
scripts/
  inspect_recording.py      segment one recording and plot it, for tuning
  build_dataset.py          segment all recordings -> data/processed/dataset.npz
  train_classifier.py       train the CNN
  train_generator.py        train the CVAE and plot generated digits
  make_synthetic.py         fake recordings, for testing without real data
src/airwriting/
  io.py                     read Sensor Logger exports onto one clock
  preprocess.py             low-pass filtering
  segmentation.py           motion detection and reset removal
  trajectory.py             world-frame, laser-pointer and phone-frame trajectories, rasterizing
  pipeline.py               recording in, labelled trajectories out
  datasets.py               packing, train/validation split, PyTorch datasets
  models/                   classifier and generator
  synthetic.py              synthetic recordings with known digit boundaries
  viz.py                    segmentation and trajectory plots
notebooks/                  for exploration
tests/                      uv run pytest
```

## Ideas for next steps

- **Reset removal.** Use the reconstructed trajectory itself, for example cut the stroke at the point where it stops looking like the digit, or learn a small model that labels each sample as digit or reset, using the plots to make the labels.
- **More and cleaner data.** Record with a still lead-in and lead-out every time, from more people, so the validation accuracy means something.
- **Classification.** Pretrain the CNN on MNIST, since our drawings are the same size, then fine-tune it on our data. We could also try a sequence model directly on the 64-point trajectories.
- **Generation.** More data first. After that, we could look at sequence models that generate the stroke point by point, and use the classifier's agreement rate as the score.
