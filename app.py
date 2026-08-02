## this is an example code , feel free to edit it
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import torch
from PIL import Image, ImageTk
from ultralytics import YOLO

from inpaint import clean_image, get_lama

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class InpaintApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Manga Text Inpainter")
        self.geometry("880x640")

        self.source_paths = []
        self.model = None
        self.lama = None
        self.results = {}  # path -> (cleaned_bgr, mask)
        self.preview_index = 0

        self._build_ui()

    def _build_ui(self):
        top = ttk.Frame(self, padding=10)
        top.pack(fill="x")

        # Device
        ttk.Label(top, text="Device:").grid(row=0, column=0, sticky="w")
        self.device_var = tk.StringVar(value="cpu")
        device_box = ttk.Combobox(top, textvariable=self.device_var, state="readonly", width=8,
                                   values=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
        device_box.grid(row=0, column=1, sticky="w", padx=5)

        # Source
        ttk.Button(top, text="Choose Image", command=self.choose_image).grid(row=0, column=2, padx=5)
        ttk.Button(top, text="Choose Folder", command=self.choose_folder).grid(row=0, column=3, padx=5)
        self.source_label = ttk.Label(top, text="No source selected")
        self.source_label.grid(row=0, column=4, sticky="w", padx=10)

        # Confidence
        ttk.Label(top, text="Confidence:").grid(row=1, column=0, sticky="w", pady=(10, 0))
        self.conf_var = tk.DoubleVar(value=0.25)
        conf_scale = ttk.Scale(top, from_=0.05, to=0.95, variable=self.conf_var, orient="horizontal", length=200)
        conf_scale.grid(row=1, column=1, columnspan=2, sticky="w", pady=(10, 0))
        self.conf_label = ttk.Label(top, text="0.25")
        self.conf_label.grid(row=1, column=3, sticky="w", pady=(10, 0))
        conf_scale.configure(command=lambda v: self.conf_label.configure(text=f"{float(v):.2f}"))

        # Classes to remove
        ttk.Label(top, text="Remove:").grid(row=2, column=0, sticky="w", pady=(10, 0))
        self.classes_var = tk.StringVar(value="text")
        classes_frame = ttk.Frame(top)
        classes_frame.grid(row=2, column=1, columnspan=3, sticky="w", pady=(10, 0))
        ttk.Radiobutton(classes_frame, text="Text only", variable=self.classes_var, value="text").pack(side="left")
        ttk.Radiobutton(classes_frame, text="SFX only", variable=self.classes_var, value="sfx").pack(side="left")
        ttk.Radiobutton(classes_frame, text="Text + SFX", variable=self.classes_var, value="text,sfx").pack(side="left")

        # Run / Export
        actions = ttk.Frame(top)
        actions.grid(row=3, column=0, columnspan=5, sticky="w", pady=(15, 0))
        self.run_button = ttk.Button(actions, text="Run", command=self.run_clicked)
        self.run_button.pack(side="left")
        self.export_button = ttk.Button(actions, text="Export", command=self.export_clicked, state="disabled")
        self.export_button.pack(side="left", padx=10)

        # Progress + status
        self.progress = ttk.Progressbar(self, mode="determinate")
        self.progress.pack(fill="x", padx=10, pady=(5, 0))
        self.status_label = ttk.Label(self, text="Ready")
        self.status_label.pack(anchor="w", padx=10, pady=(2, 5))

        # Preview
        preview_frame = ttk.Frame(self)
        preview_frame.pack(fill="both", expand=True, padx=10, pady=5)
        self.preview_label = ttk.Label(preview_frame, text="Preview will appear here", anchor="center")
        self.preview_label.pack(fill="both", expand=True)

        nav = ttk.Frame(self)
        nav.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Button(nav, text="◀ Prev", command=self.show_prev).pack(side="left")
        ttk.Button(nav, text="Next ▶", command=self.show_next).pack(side="left", padx=5)

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Choose a manga image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if path:
            self.source_paths = [path]
            self.source_label.configure(text=os.path.basename(path))

    def choose_folder(self):
        folder = filedialog.askdirectory(title="Choose a folder of manga images")
        if folder:
            paths = [
                os.path.join(folder, f)
                for f in sorted(os.listdir(folder))
                if os.path.splitext(f)[1].lower() in IMAGE_EXTS
            ]
            if not paths:
                messagebox.showwarning("No images", "That folder has no supported image files.")
                return
            self.source_paths = paths
            self.source_label.configure(text=f"{len(paths)} images from {os.path.basename(folder)}")

    def run_clicked(self):
        if not self.source_paths:
            messagebox.showwarning("No source", "Choose an image or a folder first.")
            return
        self.run_button.configure(state="disabled")
        self.export_button.configure(state="disabled")
        self.results.clear()
        self.progress.configure(maximum=len(self.source_paths), value=0)
        threading.Thread(target=self._run_pipeline, daemon=True).start()

    def _set_status(self, text):
        self.status_label.configure(text=text)

    def _run_pipeline(self):
        try:
            device = self.device_var.get()
            conf = float(self.conf_var.get())
            classes = [c.strip() for c in self.classes_var.get().split(",") if c.strip()]

            self.after(0, self._set_status, "Loading YOLO model...")
            model = YOLO("best.pt")
            name_to_id = {name: idx for idx, name in model.names.items()}
            class_ids = {name_to_id[c] for c in classes if c in name_to_id}

            self.after(0, self._set_status, "Loading inpainting model...")
            lama = get_lama(device)

            self.after(0, self._set_status, "Running detection...")
            yolo_results = model.predict(source=self.source_paths, conf=conf, device=device, save=False)

            for i, result in enumerate(yolo_results):
                self.after(0, self._set_status, f"Inpainting {i + 1}/{len(yolo_results)}...")
                cleaned, mask = clean_image(lama, result, class_ids, padding=3)
                self.results[result.path] = cleaned
                self.after(0, self._update_progress, i + 1)

            self.preview_index = 0
            self.after(0, self._on_run_done)
        except Exception as e:
            self.after(0, self._on_run_error, str(e))

    def _update_progress(self, value):
        self.progress.configure(value=value)

    def _on_run_done(self):
        self._set_status(f"Done. {len(self.results)} image(s) cleaned.")
        self.run_button.configure(state="normal")
        self.export_button.configure(state="normal")
        self._show_preview(0)

    def _on_run_error(self, message):
        self._set_status("Failed.")
        self.run_button.configure(state="normal")
        messagebox.showerror("Error", message)

    def _show_preview(self, index):
        if not self.results:
            return
        paths = list(self.results.keys())
        index = max(0, min(index, len(paths) - 1))
        self.preview_index = index

        cleaned_bgr = self.results[paths[index]]
        cleaned_rgb = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(cleaned_rgb)
        pil_img.thumbnail((820, 460))
        photo = ImageTk.PhotoImage(pil_img)
        self.preview_label.configure(
            image=photo, text=f"{os.path.basename(paths[index])} ({index + 1}/{len(paths)})", compound="top"
        )
        self.preview_label.image = photo

    def show_prev(self):
        if self.results:
            self._show_preview(self.preview_index - 1)

    def show_next(self):
        if self.results:
            self._show_preview(self.preview_index + 1)

    def export_clicked(self):
        if not self.results:
            return
        out_dir = filedialog.askdirectory(title="Choose export folder")
        if not out_dir:
            return
        for path, cleaned_bgr in self.results.items():
            stem = os.path.splitext(os.path.basename(path))[0]
            cv2.imwrite(os.path.join(out_dir, f"{stem}_clean.png"), cleaned_bgr)
        messagebox.showinfo("Exported", f"Saved {len(self.results)} image(s) to:\n{out_dir}")


if __name__ == "__main__":
    InpaintApp().mainloop()
