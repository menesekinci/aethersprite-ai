# AetherSprite AI 🌸

An AI-powered 2D sprite cleanup, loop detection, and spritesheet compilation tool designed for game developers. AetherSprite AI helps you slice walking/running cycle videos, automatically remove backgrounds and isolated noise, manually refine frames via an interactive web canvas, and export high-quality spritesheets and transparent HD GIFs directly.

![AetherSprite AI Infographic](infographic.png)

---

## Key Features 🚀

- **Smart Loop Point Detection:** Automatically analyzes video frames using Mean Squared Error (MSE) comparison to detect where a walking or running cycle naturally loops.
- **Automated Background & Noise Cleanup:**
  - Multi-seed flood-fill algorithm to clear solid or light backgrounds.
  - OpenCV **Connected Components Analysis** to automatically filter out tiny floating background noise and compression speckles (any isolated components $< 30$ pixels).
- **Interactive Web Editor:**
  - **Soft Eraser Brush:** Adjust brush size and edge softness (radial gradient) to prevent harsh cuts and preserve pixel boundaries.
  - **Dual-Ring Cursor:** Photoshop-style cursor displaying the full brush bounds (outer solid ring) and the 100% solid erase core (inner dashed ring).
  - **Per-frame Undo History:** Quick rollback on mistakes using the UI button or `Ctrl + Z` shortcuts.
  - **Background Toggler:** Toggle the editor canvas background between checkerboard grid, solid black, and deep red for easy outline inspection.
- **Flexible Frame Reprocessing:** Instantly reslice your input video to 6, 12, 24, or 48 frames, and customize the start/end frame boundaries directly from the sidebar.
- **Premium UI/UX:** Built with a stunning, responsive glassmorphic dark theme called **Sakura Night**, styled with CSS variables and custom vector brand elements.
- **High-Quality Exporting:** Compiles clean frames into a grid-centered PNG spritesheet and a high-fidelity transparent GIF saved directly to your Desktop.

---

## Tech Stack 🛠️

- **Backend:** Python 3, OpenCV (cv2), Pillow (PIL), NumPy, standard `http.server`
- **Frontend:** Vanilla HTML5, CSS3, JavaScript (Canvas API)

---

## Installation & Setup ⚙️

### Prerequisites

Ensure you have Python 3 installed on your system.

### 1. Install Dependencies

Install the required Python libraries using pip:

```bash
pip install -r requirements.txt
```

### 2. Run the Web Server

Launch the local HTTP server:

```bash
python run_web_ui.py
```

By default, the server will start on port `8500`.

### 3. Open the Editor

Open your browser and navigate to:
👉 **[http://localhost:8500](http://localhost:8500)**

---

## Usage Guide 📖

1. **Upload Video:** Drag and drop your character walk-cycle MP4 video onto the neon-framed card or click to upload.
2. **Auto-Process:** The backend automatically identifies the cycle loops, clears the white background, wipes away isolated noise dots, and slices the animation.
3. **Refine & Clean:** Select a frame from the left panel. Use the brush settings to manually erase remaining halos or outlines.
4. **Compile Assets:** Once satisfied, click **"Compile Sprite Sheet & GIF"** in the right panel.
   - Your compiled spritesheet (`wizard_walk_24f_spritesheet.png`) and HD GIF (`wizard_walk_24f_hd.gif`) will be saved directly to your **Desktop**.

---

## License 📄

This project is open-source and available under the [MIT License](LICENSE).
