# Real-Time Human Activity Recognition for Android

A native Android application that classifies physical activity from the phone's accelerometer. The app performs sensor preprocessing, feature extraction, and logistic-regression inference entirely on the device, without sending sensor readings to a server.

## What it recognizes

- Sitting or standing still
- Walking
- Walking upstairs
- Walking downstairs

## Highlights

- Streams accelerometer readings through Android's `SensorManager`.
- Removes the gravity component with a low-pass filter and smooths each axis with a Kalman filter.
- Maintains a 100-sample sliding window and refreshes the prediction every 10 samples.
- Extracts 34 statistical features from the filtered axes, signal magnitude, and sampling intervals.
- Loads a standardized multinomial logistic-regression model from a JSON asset.
- Reimplements feature standardization, logits, softmax probabilities, and confidence scoring in Kotlin for offline inference.

## Evaluation

The model was evaluated with leave-one-recording-out cross-validation on the locally collected dataset.

| Metric | Result |
| --- | ---: |
| Evaluation windows | 783 |
| Recordings | 26 |
| Classes | 4 |
| Accuracy | 92.21% |
| Macro F1-score | 0.8282 |
| Weighted F1-score | 0.9253 |

Walking and stationary activities were recognized more reliably than upstairs and downstairs motion. The reported results describe the available recordings and should not be interpreted as population-level performance.

## Processing pipeline

```text
Accelerometer stream
        |
        v
Gravity removal + per-axis Kalman filtering
        |
        v
100-sample sliding window
        |
        v
34 statistical features
        |
        v
Standardization + logistic regression + softmax
        |
        v
Activity label and confidence
```

## Technology

- Kotlin and Android SDK
- `SensorManager` and `SensorEventListener`
- Python, NumPy, pandas, and scikit-learn
- Gradle 8.7 and Android Gradle Plugin 8.5.2

## Project structure

```text
app/src/main/java/com/example/accelerometer/
  MainActivity.kt          Sensor lifecycle, preprocessing, buffering, and UI
  ActivityClassifier.kt    Feature extraction and on-device model inference
  ModelLoader.kt           JSON model deserialization
app/src/main/assets/
  activity_model.json      Exported model parameters
ml/
  train_model.py           Training, grouped evaluation, and model export
model/
  activity_model.json      Exported model artifact
```

Raw recordings, local SDK configuration, IDE metadata, generated builds, and report artifacts are intentionally excluded from version control.

## Run the Android app

1. Open the repository in Android Studio.
2. Allow Gradle to sync and install Android SDK 34 if prompted.
3. Run the `app` configuration on an Android 8.0 (API 26) or newer physical device with an accelerometer.
4. Hold the phone consistently, tap **Start Monitoring**, and wait for the first 100-sample window.

A physical device is recommended because emulator sensor behavior may not represent natural movement.

## Retrain the model

Create a `data/` directory containing CSV recordings with the following schema:

```csv
timestamp,fx,fy,fz
```

Name each file as `<Activity>_<recording-id>.csv`, install the Python dependencies, and run:

```bash
python -m pip install -r requirements.txt
python ml/train_model.py
```

Copy the resulting `model/activity_model.json` to `app/src/main/assets/activity_model.json` before rebuilding the app.

## Limitations

- The evaluation dataset is small and class-imbalanced, with substantially more walking windows.
- Performance can vary with device placement, orientation, user gait, and sensor hardware.
- The current classifier uses hand-engineered time-domain features and does not model longer temporal context.
