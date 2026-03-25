import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from capture import collect_dataset
from recognize import recognize_and_mark_attendance
from train import train_model


class AttendanceApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Smart Attendance App")
        self.root.geometry("460x320")
        self.root.resizable(False, False)

        self._events: "queue.Queue[tuple[str, str]]" = queue.Queue()
        self._busy = False

        self.name_var = tk.StringVar()
        self.samples_var = tk.StringVar(value="30")
        self.threshold_var = tk.StringVar(value="70")
        self.status_var = tk.StringVar(value="Ready")

        self._build_ui()
        self.root.after(150, self._poll_events)

    def _build_ui(self) -> None:
        frame = ttk.Frame(self.root, padding=16)
        frame.pack(fill="both", expand=True)

        title = ttk.Label(frame, text="Smart Attendance", font=("Segoe UI", 16, "bold"))
        title.pack(anchor="w", pady=(0, 14))

        form = ttk.Frame(frame)
        form.pack(fill="x")

        ttk.Label(form, text="Student name").grid(row=0, column=0, sticky="w", padx=(0, 10), pady=6)
        ttk.Entry(form, textvariable=self.name_var, width=34).grid(row=0, column=1, sticky="ew", pady=6)

        ttk.Label(form, text="Capture samples").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=6)
        ttk.Entry(form, textvariable=self.samples_var, width=34).grid(row=1, column=1, sticky="ew", pady=6)

        ttk.Label(form, text="Recognition threshold").grid(row=2, column=0, sticky="w", padx=(0, 10), pady=6)
        ttk.Entry(form, textvariable=self.threshold_var, width=34).grid(row=2, column=1, sticky="ew", pady=6)

        form.columnconfigure(1, weight=1)

        actions = ttk.Frame(frame)
        actions.pack(fill="x", pady=(18, 10))

        self.capture_btn = ttk.Button(actions, text="1) Register Student", command=self._on_capture)
        self.capture_btn.pack(fill="x", pady=4)

        self.train_btn = ttk.Button(actions, text="2) Train Model", command=self._on_train)
        self.train_btn.pack(fill="x", pady=4)

        self.recognize_btn = ttk.Button(actions, text="3) Start Attendance", command=self._on_recognize)
        self.recognize_btn.pack(fill="x", pady=4)

        ttk.Label(frame, text="Status").pack(anchor="w", pady=(12, 2))
        ttk.Label(frame, textvariable=self.status_var, foreground="#1f4f8f").pack(anchor="w")

        hint = ttk.Label(
            frame,
            text="Webcam windows open separately. Press 'q' in webcam window to stop.",
            foreground="#555",
        )
        hint.pack(anchor="w", pady=(12, 0))

    def _set_busy(self, value: bool) -> None:
        self._busy = value
        state = "disabled" if value else "normal"
        self.capture_btn.configure(state=state)
        self.train_btn.configure(state=state)
        self.recognize_btn.configure(state=state)

    def _run_async(self, title: str, func, *args) -> None:
        if self._busy:
            return

        self._set_busy(True)
        self.status_var.set(f"Running: {title}...")

        def worker() -> None:
            try:
                func(*args)
                self._events.put(("ok", f"Completed: {title}"))
            except Exception as exc:
                self._events.put(("error", f"{title} failed: {exc}"))

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

    def _poll_events(self) -> None:
        try:
            kind, message = self._events.get_nowait()
        except queue.Empty:
            self.root.after(150, self._poll_events)
            return

        self._set_busy(False)
        self.status_var.set(message)

        if kind == "error":
            messagebox.showerror("Error", message)
        else:
            messagebox.showinfo("Done", message)

        self.root.after(150, self._poll_events)

    def _parse_positive_int(self, raw: str, field_name: str) -> int:
        try:
            value = int(raw)
        except ValueError:
            raise ValueError(f"{field_name} must be a whole number")
        if value <= 0:
            raise ValueError(f"{field_name} must be greater than 0")
        return value

    def _parse_positive_float(self, raw: str, field_name: str) -> float:
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"{field_name} must be a number")
        if value <= 0:
            raise ValueError(f"{field_name} must be greater than 0")
        return value

    def _on_capture(self) -> None:
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("Missing value", "Please enter a student name.")
            return

        try:
            samples = self._parse_positive_int(self.samples_var.get().strip(), "Capture samples")
        except ValueError as exc:
            messagebox.showwarning("Invalid value", str(exc))
            return

        self._run_async("Register Student", collect_dataset, name, samples)

    def _on_train(self) -> None:
        self._run_async("Train Model", train_model)

    def _on_recognize(self) -> None:
        try:
            threshold = self._parse_positive_float(
                self.threshold_var.get().strip(),
                "Recognition threshold",
            )
        except ValueError as exc:
            messagebox.showwarning("Invalid value", str(exc))
            return

        self._run_async("Start Attendance", recognize_and_mark_attendance, threshold)


def main() -> None:
    root = tk.Tk()
    app = AttendanceApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
