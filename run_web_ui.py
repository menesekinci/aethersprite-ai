import http.server
import socketserver
import os
import json
import base64
import cv2
import numpy as np
from PIL import Image
import shutil

PORT = 8500
PROJECT_DIR = r"C:\Users\muham\.gemini\antigravity\scratch\sprite-automation"
BRAIN_DIR = r"C:\Users\muham\.gemini\antigravity\brain\63fd6dec-e90f-457d-b02c-63b3db3dcbe6"
FRAMES_DIR = os.path.join(BRAIN_DIR, "scratch", "normalized_frames")
DESKTOP_DIR = r"C:\Users\muham\Desktop"

os.makedirs(FRAMES_DIR, exist_ok=True)

# We will dynamically populate this list after a video is processed.
# Initially, it will be frame_000.png to frame_023.png (index 0 to 23).
TOTAL_SAVED_FRAMES = 24

def bleed_texture_opencv(img_bgra, iterations=8):
    b, g, r, a = cv2.split(img_bgra)
    _, mask = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY)
    curr_rgb = cv2.merge([b, g, r])
    curr_mask = mask.copy()
    
    kernel = np.ones((3, 3), dtype=np.uint8)
    for _ in range(iterations):
        dilated_rgb = cv2.dilate(curr_rgb, kernel)
        dilated_mask = cv2.dilate(curr_mask, kernel)
        
        # Replace transparent pixels that are now covered by the dilated mask
        new_pixels = (curr_mask == 0) & (dilated_mask > 0)
        curr_rgb[new_pixels] = dilated_rgb[new_pixels]
        curr_mask = dilated_mask
        
    return cv2.merge([curr_rgb[:,:,0], curr_rgb[:,:,1], curr_rgb[:,:,2], a])

def find_loop_point(frames):
    if len(frames) < 15:
        return len(frames) - 1
    
    ref_frame = frames[0]
    diffs = []
    
    for idx, f in enumerate(frames):
        diff = cv2.absdiff(ref_frame, f)
        mean_diff = np.mean(diff)
        diffs.append((idx, mean_diff))
        
    # Find local minima (starting from index 10 to avoid initial similarity)
    local_minima = []
    for i in range(10, len(diffs) - 2):
        prev2 = diffs[i-2][1]
        prev1 = diffs[i-1][1]
        curr = diffs[i][1]
        nxt1 = diffs[i+1][1]
        nxt2 = diffs[i+2][1]
        
        if curr < prev1 and curr < nxt1 and curr < prev2 and curr < nxt2:
            local_minima.append((i, curr))
            
    if local_minima:
        # Sort by lowest difference score
        local_minima.sort(key=lambda x: x[1])
        print(f"Detected loop point at frame {local_minima[0][0]} with score {local_minima[0][1]:.2f}")
        return local_minima[0][0]
        
    # Fallback to last frame
    print("No loop point found. Defaulting to entire video duration.")
    return len(frames) - 1

def process_video_file(video_path, total_frames=24, start_frame=0, end_frame=-1):
    print(f"Extracting and processing video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception("Could not open video file.")
        
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    
    raw_cleaned_frames = []
    
    # 1. Clean background, erode alpha, and bleed texture for ALL frames
    for i in range(frame_count):
        ret, frame = cap.read()
        if not ret:
            break
            
        bgra = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
        
        # Border flood fill to clear background
        mask = np.zeros((h + 2, w + 2), np.uint8)
        lo_diff = (20, 20, 20)
        up_diff = (20, 20, 20)
        temp_img = frame.copy()
        
        border_seeds = []
        for x in range(0, w, 5):
            border_seeds.append((x, 0))
            border_seeds.append((x, h - 1))
        for y in range(0, h, 5):
            border_seeds.append((0, y))
            border_seeds.append((w - 1, y))
            
        for pt in border_seeds:
            b_val, g_val, r_val = frame[pt[1], pt[0]]
            if r_val > 220 and g_val > 220 and b_val > 220:
                cv2.floodFill(temp_img, mask, pt, (0, 255, 0), lo_diff, up_diff, cv2.FLOODFILL_FIXED_RANGE)
                
        bg_mask = mask[1:h+1, 1:w+1]
        bgra[bg_mask == 1] = [0, 0, 0, 0]
        
        # Connected components to clean trapped white regions
        b_ch, g_ch, r_ch, a_ch = cv2.split(bgra)
        near_white = (a_ch > 0) & (r_ch > 230) & (g_ch > 230) & (b_ch > 230)
        near_white_uint8 = near_white.astype(np.uint8) * 255
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(near_white_uint8)
        
        for lbl in range(1, num_labels):
            size = stats[lbl, cv2.CC_STAT_AREA]
            if size > 15:
                bgra[labels == lbl] = [0, 0, 0, 0]
                
        # Erode alpha (2px)
        b_base, g_base, r_base, a_base = cv2.split(bgra)
        kernel = np.ones((3, 3), np.uint8)
        eroded_a = cv2.erode(a_base, kernel, iterations=2)
        
        # Clean tiny isolated floating noise components in the alpha channel
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(eroded_a)
        for lbl in range(1, num_labels):
            size = stats[lbl, cv2.CC_STAT_AREA]
            if size < 30:  # Clear components smaller than 30 pixels
                eroded_a[labels == lbl] = 0
                
        bgra_eroded = cv2.merge([b_base, g_base, r_base, eroded_a])
        
        # Texture bleed
        bgra_cleaned = bleed_texture_opencv(bgra_eroded)
        raw_cleaned_frames.append(bgra_cleaned)
        
    cap.release()
    
    if not raw_cleaned_frames:
        raise Exception("No frames extracted from the video.")
        
    # 2. Find Loop Point
    if end_frame == -1:
        loop_end = find_loop_point(raw_cleaned_frames)
    else:
        loop_end = min(end_frame, len(raw_cleaned_frames) - 1)
        
    start_frame = min(start_frame, loop_end)
    
    # 3. Select total_frames evenly spaced frames between start_frame and loop_end
    indices = np.linspace(start_frame, loop_end, total_frames, dtype=int)
    print(f"Selected frame indices: {list(indices)}")
    
    cycle_frames = [raw_cleaned_frames[idx] for idx in indices]
    
    # 4. Calculate bounding boxes of selected frames to center them
    bboxes = []
    for f in cycle_frames:
        pts = np.argwhere(f[:, :, 3] > 0)
        if len(pts) > 0:
            ymin, xmin = pts.min(axis=0)
            ymax, xmax = pts.max(axis=0)
            bboxes.append((xmin, ymin, xmax - xmin + 1, ymax - ymin + 1))
        else:
            bboxes.append((0, 0, 0, 0))
            
    valid_bboxes = [b for b in bboxes if b[2] > 0 and b[3] > 0]
    if not valid_bboxes:
        raise Exception("No character found in the selected cycle frames.")
        
    max_w = max(b[2] for b in valid_bboxes)
    max_h = max(b[3] for b in valid_bboxes)
    
    # Define cell size
    padding_bottom = 16
    cell_size = int(np.ceil((max(max_w, max_h) + padding_bottom + 16) / 32) * 32)
    if cell_size < 128:
        cell_size = 128
        
    print(f"Centering character into {cell_size}x{cell_size} cells...")
    
    # Clear output directory
    for f in os.listdir(FRAMES_DIR):
        if f.endswith(".png"):
            os.remove(os.path.join(FRAMES_DIR, f))
            
    # Normalize and save total_frames frames as frame_000.png to frame_XXX.png
    for idx, (frame, bbox) in enumerate(zip(cycle_frames, bboxes)):
        xmin, ymin, bw, bh = bbox
        cell = np.zeros((cell_size, cell_size, 4), dtype=np.uint8)
        
        if bw > 0 and bh > 0:
            char_crop = frame[ymin:ymin+bh, xmin:xmin+bw]
            dest_x = (cell_size - bw) // 2
            dest_y = cell_size - bh - padding_bottom
            
            if dest_y < 0:
                char_crop = char_crop[-dest_y:, :]
                bh = char_crop.shape[0]
                dest_y = 0
                
            cell[dest_y:dest_y+bh, dest_x:dest_x+bw] = char_crop
            
        out_path = os.path.join(FRAMES_DIR, f"frame_{idx:03d}.png")
        cv2.imwrite(out_path, cell)
        
    print(f"Successfully saved {total_frames} frames to {FRAMES_DIR}")
    return loop_end, frame_count


class SpriteEditorHandler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        # Default static server path: project_dir/web
        web_dir = os.path.join(PROJECT_DIR, "web")
        rel_path = path.lstrip("/")
        if not rel_path or rel_path == "":
            rel_path = "index.html"
        return os.path.join(web_dir, rel_path)

    def do_GET(self):
        if self.path == "/api/frames":
            self.handle_get_frames()
        elif self.path.startswith("/frames/"):
            self.handle_get_frame_file()
        else:
            super().do_GET()

    def do_POST(self):
        if self.path == "/api/save_frame":
            self.handle_save_frame()
        elif self.path == "/api/generate_assets":
            self.handle_generate_assets()
        elif self.path == "/api/upload_video":
            self.handle_upload_video()
        elif self.path == "/api/reprocess_video":
            self.handle_reprocess_video()
        else:
            self.send_error(404, "Endpoint not found")

    def handle_get_frames(self):
        # Return the list of 24 frames
        frames = []
        for idx in range(TOTAL_SAVED_FRAMES):
            filename = f"frame_{idx:03d}.png"
            # Verify if file exists, if not send dummy response
            if os.path.exists(os.path.join(FRAMES_DIR, filename)):
                frames.append({
                    "index": idx,
                    "name": filename,
                    "url": f"/frames/{filename}"
                })
        
        response_data = json.dumps(frames).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response_data)))
        self.end_headers()
        self.wfile.write(response_data)

    def handle_get_frame_file(self):
        # Directly serve the frame file bypassing translate_path to solve sandbox issue
        filename = self.path.split("/frames/")[-1].split("?")[0]
        file_path = os.path.join(FRAMES_DIR, filename)
        
        if os.path.exists(file_path) and os.path.isfile(file_path):
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            stat = os.stat(file_path)
            self.send_header("Content-Length", str(stat.st_size))
            self.end_headers()
            with open(file_path, "rb") as f:
                self.wfile.write(f.read())
        else:
            self.send_error(404, "Frame file not found")

    def handle_save_frame(self):
        content_length = int(self.headers['Content-Length'])
        post_data = self.rfile.read(content_length)
        data = json.loads(post_data.decode("utf-8"))
        
        filename = data.get("name")
        image_data_uri = data.get("image")
        
        if not filename or not image_data_uri:
            self.send_error(400, "Missing filename or image data")
            return
            
        header, encoded = image_data_uri.split(",", 1)
        image_bytes = base64.b64decode(encoded)
        
        target_path = os.path.join(FRAMES_DIR, filename)
        with open(target_path, "wb") as f:
            f.write(image_bytes)
            
        print(f"Saved edited frame: {filename}")
        
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"status": "success", "message": f"{filename} saved"}).encode("utf-8"))

    def handle_upload_video(self):
        try:
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode("utf-8"))
            
            video_data_uri = data.get("video") # data:video/mp4;base64,AAAA...
            total_frames = int(data.get("total_frames", 24))
            start_frame = int(data.get("start_frame", 0))
            end_frame = int(data.get("end_frame", -1))
            
            if not video_data_uri:
                self.send_error(400, "Missing video data")
                return
                
            header, encoded = video_data_uri.split(",", 1)
            video_bytes = base64.b64decode(encoded)
            
            video_path = os.path.join(PROJECT_DIR, "uploaded_video.mp4")
            with open(video_path, "wb") as f:
                f.write(video_bytes)
                
            global TOTAL_SAVED_FRAMES
            TOTAL_SAVED_FRAMES = total_frames
            
            # Process video dynamically
            loop_end, total_raw_frames = process_video_file(video_path, total_frames, start_frame, end_frame)
            
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "status": "success", 
                "message": f"Video {total_frames} kareye parcalandi.",
                "total_raw_frames": total_raw_frames,
                "detected_loop_end": loop_end
            }).encode("utf-8"))
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.send_error(500, f"Error processing uploaded video: {str(e)}")

    def handle_reprocess_video(self):
        try:
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode("utf-8"))
            
            total_frames = int(data.get("total_frames", 24))
            start_frame = int(data.get("start_frame", 0))
            end_frame = int(data.get("end_frame", -1))
            
            video_path = os.path.join(PROJECT_DIR, "uploaded_video.mp4")
            if not os.path.exists(video_path):
                self.send_error(400, "Henuz yuklenmis bir video yok.")
                return
                
            global TOTAL_SAVED_FRAMES
            TOTAL_SAVED_FRAMES = total_frames
            
            loop_end, total_raw_frames = process_video_file(video_path, total_frames, start_frame, end_frame)
            
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "status": "success",
                "message": f"Video {total_frames} kareye yeniden parcalandi.",
                "total_raw_frames": total_raw_frames,
                "detected_loop_end": loop_end
            }).encode("utf-8"))
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.send_error(500, f"Error reprocessing video: {str(e)}")

    def handle_generate_assets(self):
        try:
            selected_frames_cv = []
            selected_frames_pil = []
            target_size = 128
            
            for idx in range(TOTAL_SAVED_FRAMES):
                filename = f"frame_{idx:03d}.png"
                path = os.path.join(FRAMES_DIR, filename)
                if os.path.exists(path):
                    # For Sprite Sheet
                    img_cv = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                    if img_cv is not None:
                        resized_cv = cv2.resize(img_cv, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
                        selected_frames_cv.append(resized_cv)
                    # For GIF
                    img_pil = Image.open(path).convert("RGBA")
                    alpha = img_pil.split()[3]
                    im_p = img_pil.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=255)
                    mask = Image.eval(alpha, lambda a: 255 if a == 0 else 0)
                    im_p.paste(255, mask)
                    im_p.info['transparency'] = 255
                    selected_frames_pil.append(im_p)

            if not selected_frames_cv:
                self.send_error(400, "No frames available to compile assets.")
                return

            # Save Sprite Sheet
            spritesheet = np.hstack(selected_frames_cv)
            local_sheet_path = os.path.join(BRAIN_DIR, "scratch", "spritesheet_0_60_24f_128.png")
            desktop_sheet_path = os.path.join(DESKTOP_DIR, "wizard_walk_24f_spritesheet.png")
            cv2.imwrite(local_sheet_path, spritesheet)
            shutil.copy(local_sheet_path, desktop_sheet_path)
            
            # Save HD GIF
            hd_gif_frames = []
            for idx in range(TOTAL_SAVED_FRAMES):
                filename = f"frame_{idx:03d}.png"
                path = os.path.join(FRAMES_DIR, filename)
                if os.path.exists(path):
                    img_pil = Image.open(path).convert("RGBA")
                    alpha = img_pil.split()[3]
                    im_p = img_pil.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=255)
                    mask = Image.eval(alpha, lambda a: 255 if a == 0 else 0)
                    im_p.paste(255, mask)
                    im_p.info['transparency'] = 255
                    hd_gif_frames.append(im_p)
            
            local_gif_path = os.path.join(BRAIN_DIR, "scratch", "wizard_walk_24f_hd.gif")
            desktop_gif_path = os.path.join(DESKTOP_DIR, "wizard_walk_24f_hd.gif")
            
            hd_gif_frames[0].save(
                local_gif_path,
                save_all=True,
                append_images=hd_gif_frames[1:],
                optimize=False,
                duration=60,
                loop=0,
                disposal=2
            )
            shutil.copy(local_gif_path, desktop_gif_path)
            
            print("Successfully generated assets and updated Desktop.")
            
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "success", "message": "Assets compiled successfully!"}).encode("utf-8"))
        except Exception as e:
            self.send_error(500, f"Error generating assets: {str(e)}")

def run():
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", PORT), SpriteEditorHandler) as httpd:
        print(f"Sprite Editor Sunucusu calisiyor: http://localhost:{PORT}")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nSunucu kapatiliyor...")

if __name__ == "__main__":
    run()
