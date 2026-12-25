# 📱 Lumat Edge HAR — Spatiotemporal Action Recognition Android Client

Welcome to the **Lumat Edge HAR** mobile module, a premium native Android application for edge-computed spatiotemporal human action recognition. 

This client operates as an interactive mobile deep learning workbench, allowing users to load optimized PyTorch Mobile Lite (`.ptl`) checkpoints and run offline, on-device inference, or seamlessly stream video inputs to high-performance cloud backends to compile spatiotemporal Grad-CAM attention overlays.

---

## 🎨 Mobile Interface & Operational Panels

The application's interface features a sleek, dark HSL theme, providing three distinct spatiotemporal processing states:

### 1. Camera Preview
Shows the live camera picture and lets the user choose a model file. **Live classification is not available yet.** Earlier versions showed demonstration text here: random actions, "32 FPS", "4 ms" and a skeleton. None of it was measured, and it has been removed.

---

### 2. 100% Offline On-Device Inference (PyTorch Mobile Lite)
Loads serialized lightweight mobile checkpoints (`.ptl`) to classify local video files completely offline with zero server dependencies:

<p align="center">
  <img src="images/offline_inference.jpg" width="360" alt="Offline On-Device Inference">
</p>

* **Core Features:**
  * **PyTorch Mobile Lite Integration:** Runs the model on the CPU of the phone.
  * **Latency & Performance Metrics:** Automatically outputs a detailed execution checklist:
    * **Execution Latency:** time measured for this run, with video decoding.
    * **Input:** 10 frames of 112x112 pixels.
  * **Chatbot Assistant Interface:** Displays friendly chatbot summaries describing model outcomes, classification confidences, and offline performance statistics.

---

### 3. Decoupled Online Cloud Inference (Grad-CAM Visualizer)
Allows users to switch to online cloud mode to stream video segments to the Flask REST backend and compile visual explanations:

<p align="center">
  <img src="images/online_inference.jpg" width="360" alt="Online Cloud Grad-CAM Inference">
</p>

* **Core Features:**
  * **Spatiotemporal Visual Interpretability:** Leverages the cloud server to run 3D Grad-CAM analysis, sending back processed spatiotemporal visual attention heatmaps overlay animations.
  * **One-Click Streaming:** Compiles direct multi-threaded video downloads, crops frame sequences, executes inference, and updates the mobile client UI.
  * **Dual-Mode Switch:** Simple toggle switch at the bottom lets users switch between **Offline (Edge)** and **Online (Cloud)** modes instantly.

---

## 📦 Pre-Built Release Binaries
We have compiled and packaged a pre-built Android release binary for rapid evaluation:
* **APK Location:** [📂 Android/apk/LUMAT.apk](apk/LUMAT.apk) *(Size: ~12.4 MB)*
* **Note:** this file is an older build. Its camera screen still shows the demonstration text, not real predictions. Build from source for the corrected version.
* **Prerequisites:** Android 9.0 (API Level 28) or higher with camera permissions granted.

---

## 🔨 Compiling & Building the APK from Source

If you wish to compile the application from scratch or customize the on-device interface, follow these steps to build the APK using Android Studio:

### 1. Download & Install Android Studio
1. Navigate to the official developer portal: [Android Studio Downloads](https://developer.android.com/studio).
2. Download the installer matching your operating system (Windows, macOS, or Linux).
3. Run the installer and complete the setup. **Recommended:** Choose the *Standard Installation* which automatically installs the latest Android SDK, SDK Build-Tools, and virtual device emulators.

### 2. Import the Project into Android Studio
1. Launch Android Studio.
2. On the welcome screen, click **Open** (or navigate to **File > Open** inside the IDE).
3. Navigate to the root directory where you cloned this repository and select the **`Android`** folder (containing `build.gradle` and `settings.gradle`).
4. Click **OK**. Android Studio will import the project and automatically trigger a **Gradle Sync** to download the required PyTorch Mobile Lite libraries, OpenCV SDK dependencies, and system build plugins. *(Ensure you have a stable internet connection).*

### 3. Configure PyTorch Mobile Lite Weights
1. Ensure the optimized PyTorch Mobile Lite model weights file (`ucf101_run_best.ptl` or similar) is present in the assets directory.
2. If the folder or weights are missing, copy your serialized `.ptl` checkpoint into:
   ```text
   Android/app/src/main/assets/ucf101_run_best.ptl
   ```

### 4. Build the Release / Debug APK
1. **To build a Debug APK (Fastest):**
   - Click on the **Build** menu in the top menu bar.
   - Select **Build Bundle(s) / APK(s) > Build APK(s)**.
   - Android Studio will compile the Gradle pipeline. Once complete, a popup notification will appear in the bottom-right corner. Click **locate** to open the target folder containing the compiled debug binary (`app-debug.apk`).
2. **To compile a Signed Release APK:**
   - Click **Build > Generate Signed Bundle / APK...**.
   - Select **APK** and click **Next**.
   - Select or create a secure Keystore Path, enter password credentials, and select the **release** build variant.
   - Click **Finish** to compile the optimized production-ready release APK.

### 5. Install & Run on Device
* **Hardware Device (Recommended):**
  1. Enable **Developer Options** and turn on **USB Debugging** on your Android smartphone (go to *Settings > About Phone*, tap *Build Number* 7 times, then go to *System > Developer Options*).
  2. Connect your phone to your workstation via USB.
  3. Select your device from the hardware dropdown menu at the top of Android Studio, and click the green **Run (▶)** button to compile, deploy, and launch the app.
* **Software Emulator:** You can also run the app inside a simulated environment by creating a Virtual Device in the **Device Manager** panel and clicking the **Run (▶)** button.

---

## 🛠️ Folder Structure & Architecture

```text
Android/
├── apk/                    # Compiled release APK
│   └── LUMAT.apk           # Pre-built mobile binary (~12.4 MB)
├── app/                    # Primary application source folder
│   ├── src/                # Java/Kotlin classes & XML layout assets
│   │   ├── main/
│   │   │   ├── assets/     # Compiled PyTorch Mobile Lite (.ptl) weights
│   │   │   └── res/        # UI styles, colors, and layout configurations
│   └── build.gradle        # App module dependencies
├── gradle/                 # Gradle wrappers
├── images/                 # App preview screenshots
│   ├── realtime_hud.jpg
│   ├── offline_inference.jpg
│   └── online_inference.jpg
├── build.gradle            # Root Gradle project configuration
└── README.md               # This documentation file
```
