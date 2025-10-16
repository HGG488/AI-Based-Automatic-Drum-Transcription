import tkinter as tk
from tkinter import filedialog, ttk, messagebox
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import sounddevice as sd
from CNN import CNN
from Seq_CRNN import CRNN
import torch
import os
from madmom.features.downbeats import RNNDownBeatProcessor, DBNDownBeatTrackingProcessor
from lilypond_generator import LilypondGenerator
import subprocess
from PIL import Image, ImageTk
from trainResNet import ResNetDrumClassifier
from matplotlib.lines import Line2D

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

CLASSES = ['KD', 'SD', 'HH', 'TT', 'CY', 'OT']

class AnalystPage(tk.Frame):
    def __init__(self, master):
        super().__init__(master)
        self.pack(fill="both", expand=True)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_type = tk.StringVar(value="CNN")
        self.model = None
        self.model_paths = {
            "CNN": r"checkpoints\cnn_epoch50_f1_0_8034_20250608-003310.pth",
            "CRNN": r"checkpoints\crnn_seq_epoch300_f1_20250607-221526.pth",
            "ResNet":r"checkpoints_resnet\resnet_epoch20_val0_1483.pth"
        }
        self.load_model()

        self.file_path = None
        self.y = None
        self.sr = None
        self.onset_times = None
        self.beat_times = None
        self.downbeat_times = None
        self.tempo = None
        self.predictions = {}
        self.clip_duration = 0.15
        self.offset = 0.025
        self.window_size = 10.0
        self.sequence_length = 10
        self.sequence_duration = self.clip_duration * self.sequence_length

        self.slider_value = tk.DoubleVar()
        self.create_widgets()

        self.placeholder_img = Image.open("images/image_drum.jpg")
        self.placeholder_img = self.placeholder_img.resize((800, 500), Image.Resampling.LANCZOS)
        self.tk_placeholder_img = ImageTk.PhotoImage(self.placeholder_img)
        self.placeholder_label = tk.Label(self.waveform_frame, image=self.tk_placeholder_img)
        self.placeholder_label.pack(expand=True)

    def create_widgets(self):
        control_frame = tk.Frame(self)
        control_frame.pack(pady=10)

        tk.Button(control_frame, text="Incarca fisier audio", command=self.load_audio).pack(side=tk.LEFT, padx=5)
        tk.Label(control_frame, text="Selecteaza model:").pack(side=tk.LEFT, padx=5)

        model_dropdown = ttk.Combobox(control_frame, textvariable=self.model_type, values=["CNN", "CRNN","ResNet"],
                                      state="readonly")
        model_dropdown.pack(side=tk.LEFT, padx=5)
        model_dropdown.bind("<<ComboboxSelected>>", self.on_model_change)

        tk.Button(control_frame, text="Genereaza Partitura", command=self.generate_score).pack(side=tk.LEFT, padx=5)

        self.waveform_frame = tk.Frame(self)
        self.waveform_frame.pack(fill="both", expand=True)

        self.slider = tk.Scale(self, from_=0, to=1, resolution=0.1,
                               orient=tk.HORIZONTAL, variable=self.slider_value,
                               label="Pozitie în melodie (secunde)",
                               command=self.update_window)
        self.slider.pack(fill="x", padx=50, pady=10)

        self.spec_frame = tk.Frame(self)
        self.spec_frame.pack(fill="both", expand=True)

    def load_model(self):
        model_type = self.model_type.get()
        if model_type == "CNN":
            self.model = CNN().to(self.device)
        elif model_type == "CRNN":
            self.model = CRNN(hidden_size=64).to(self.device)
        elif model_type == "ResNet":
            self.model = ResNetDrumClassifier().to(self.device)
        else:
            raise ValueError("Model necunoscut")

        try:
            self.model.load_state_dict(torch.load(self.model_paths[model_type], map_location=self.device))
            self.model.eval()
            print(f"Model {model_type} incarcat din {self.model_paths[model_type]}")
        except Exception as e:
            print(f"Eroare la incarcarea modelului {model_type}: {e}")

    def on_model_change(self, event):
        self.load_model()

    def compute_predictions(self, onset_time):
        sr = self.sr
        duration = self.clip_duration
        offset = self.offset

        if self.model_type.get() in ["CNN","ResNet"]:
            start_time = max(onset_time - offset, 0)
            start_sample = int(start_time * sr)
            end_sample = int((start_time + duration) * sr)

            clip = np.zeros(int(duration * sr), dtype=np.float32)
            y_clip = self.y[start_sample:end_sample]
            clip[:min(len(clip), len(y_clip))] = y_clip[:min(len(clip), len(y_clip))]

            S = librosa.feature.melspectrogram(y=clip, sr=sr, n_fft=2048, hop_length=512,
                                               win_length=2048, n_mels=128, fmin=20, fmax=20000, center=True)
            S_dB = librosa.power_to_db(S, ref=np.max)
            mel_tensor = torch.tensor(S_dB, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

            with torch.no_grad():
                logits = self.model(mel_tensor.to(self.device))
                probs = torch.sigmoid(logits).squeeze().cpu().numpy()

        else:
            sequence_duration = self.sequence_duration
            start_time = max(onset_time - sequence_duration / 2, 0)
            end_time = min(start_time + sequence_duration, self.duration)
            start_sample = int(start_time * sr)
            end_sample = int(end_time * sr)

            clip = np.zeros(int(sequence_duration * sr), dtype=np.float32)
            y_clip = self.y[start_sample:end_sample]
            clip[:min(len(clip), len(y_clip))] = y_clip[:min(len(clip), len(y_clip))]

            specs = []
            times = np.linspace(start_time, start_time + sequence_duration - duration, self.sequence_length)
            for t in times:
                s_start = int((t - offset) * sr)
                s_end = int((t - offset + duration) * sr)
                s_clip = np.zeros(int(duration * sr), dtype=np.float32)
                y_s_clip = self.y[s_start:s_end] if s_start >= 0 else self.y[:s_end]
                s_clip[:min(len(s_clip), len(y_s_clip))] = y_s_clip[:min(len(s_clip), len(y_s_clip))]
                S = librosa.feature.melspectrogram(y=s_clip, sr=sr, n_fft=2048, hop_length=512,
                                                   win_length=2048, n_mels=128, fmin=20, fmax=20000, center=True)
                S_dB = librosa.power_to_db(S, ref=np.max)
                specs.append(torch.tensor(S_dB, dtype=torch.float32).unsqueeze(0))
            mel_tensor = torch.stack(specs).unsqueeze(0)

            with torch.no_grad():
                logits = self.model(mel_tensor.to(self.device))
                probs = torch.sigmoid(logits).squeeze().cpu().numpy()[self.sequence_length // 2]

        return probs

    def load_audio(self):
        path = filedialog.askopenfilename(filetypes=[("Audio Files", "*.wav *.mp3")])
        if not path:
            return

        file_name = os.path.splitext(os.path.basename(path))[0]
        target_path = f"separated/htdemucs/{file_name}/drums.wav"

        if not os.path.exists(target_path):
            try:
                subprocess.run(["demucs", path], check=True)
            except Exception as e:
                messagebox.showerror("Eroare", f"Eroare la rularea Demucs:\n{e}")
                return

        if not os.path.exists(target_path):
            messagebox.showerror("Eroare", f"Nu s-a gasit fisierul de tobe generat: {target_path}")
            return

        self.file_path = target_path
        self.y, self.sr = librosa.load(self.file_path, sr=44100)
        self.onset_times = librosa.onset.onset_detect(y=self.y, sr=self.sr, units='time')
        self.duration = librosa.get_duration(y=self.y, sr=self.sr)

        tempo, beat_frames = librosa.beat.beat_track(y=self.y, sr=self.sr)
        self.tempo = float(tempo[0] if isinstance(tempo, np.ndarray) else tempo)
        self.beat_times = librosa.frames_to_time(beat_frames, sr=self.sr)

        proc = RNNDownBeatProcessor()
        act = proc(self.file_path)
        dbn = DBNDownBeatTrackingProcessor(beats_per_bar=[4], fps=100)
        downbeats = dbn(act)
        self.downbeat_times = downbeats[downbeats[:, 1] == 1][:, 0]

        self.predictions = {}
        for onset in self.onset_times:
            probs = self.compute_predictions(onset)
            top_indices = np.argsort(probs)[-2:][::-1]
            self.predictions[onset] = [(CLASSES[i], probs[i]) for i in top_indices]

        print(f"Tempo estimat: {self.tempo:.2f} BPM")
        print(f"Downbeats detectate: {len(self.downbeat_times)}")
        print(f"Predictii calculate pentru {len(self.predictions)} onset-uri.")

        self.slider.config(to=max(0, self.duration - self.window_size), resolution=0.1)
        self.display_waveform(start_time=0.0)

    def generate_score(self):
        if not hasattr(self, 'predictions') or not self.predictions:
            messagebox.showerror("Eroare", "incarca un fisier audio mai intai!")
            return
        generator = LilypondGenerator(
            self.onset_times,
            self.downbeat_times,
            self.beat_times,
            self.predictions,
            self.file_path,
            self.tempo
        )
        generator.generate_score()

    def display_waveform(self, start_time):
        if hasattr(self, "placeholder_label") and self.placeholder_label.winfo_exists():
            self.placeholder_label.destroy()
        else:
            for widget in self.waveform_frame.winfo_children():
                widget.destroy()

        fig, ax = plt.subplots(figsize=(10, 3))
        librosa.display.waveshow(self.y, sr=self.sr, alpha=0.6, ax=ax)

        self.downbeat_objects = []
        for t in self.downbeat_times:
            line = ax.axvline(t, color='purple', linestyle='-', linewidth=4)
            line.set_visible(start_time <= t <= start_time + self.window_size)
            self.downbeat_objects.append((line, t))


        self.beatline_objects = []
        for t in self.beat_times:
            line = ax.axvline(t, color='yellow', linestyle='-', linewidth=2.6)
            line.set_visible(start_time <= t <= start_time + self.window_size)
            self.beatline_objects.append((line, t))

        self.vline_objects = []
        for t in self.onset_times:
            line = ax.axvline(t, color='r', linestyle='--', linewidth=1.2, picker=True)
            line.set_visible(start_time <= t <= start_time + self.window_size)
            self.vline_objects.append((line, t))

        ax.set_xlim(start_time, start_time + self.window_size)
        ax.set_ylim(-1, 1)
        ax.set_title("Click pe onhit pentru a reda sunetul si a afisa spectograma")

        legend_elements = [
            Line2D([0], [0], color='purple', lw=2.5, label='Downbeats'),
            Line2D([0], [0], color='yellow', lw=1.5, label='Beats'),
            Line2D([0], [0], color='red', linestyle='--', lw=1.2, label='Onhits')
        ]
        ax.legend(handles=legend_elements, loc='upper right')

        self.fig = fig
        self.ax = ax
        self.canvas = FigureCanvasTkAgg(fig, master=self.waveform_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self.fig.canvas.mpl_connect('pick_event', self.on_pick)

    def update_window(self, val):
        start_time = float(val)
        self.ax.set_xlim(start_time, start_time + self.window_size)
        for line, t in self.vline_objects:
            line.set_visible(start_time <= t <= start_time + self.window_size)
        for line, t in self.beatline_objects:
            line.set_visible(start_time <= t <= start_time + self.window_size)
        for line, t in self.downbeat_objects:
            line.set_visible(start_time <= t <= start_time + self.window_size)
        self.canvas.draw()

    def get_subdivision(self, onset_time, beats_per_bar=4, subdivisions_per_beat=4):
        for i in range(len(self.downbeat_times) - 1):
            start = self.downbeat_times[i]
            end = self.downbeat_times[i + 1]
            if start <= onset_time < end:
                measure_index = i
                measure_duration = end - start
                time_in_measure = onset_time - start
                beat_duration = measure_duration / beats_per_bar
                beat_index = int(time_in_measure // beat_duration)
                time_in_beat = time_in_measure % beat_duration
                subdiv_duration = beat_duration / subdivisions_per_beat
                subdiv_index = int(time_in_beat // subdiv_duration)
                return measure_index, beat_index, subdiv_index
        return None, None, None

    def on_pick(self, event):
        for line, t in self.vline_objects:
            if event.artist == line:
                measure, beat, subdiv = self.get_subdivision(t)
                print(f"Onset la {t:.3f}s , Masura {measure}, beat {beat}, subdiviziune {subdiv}")
                self.play_and_show_spectrogram(t, measure, beat, subdiv)
                break

    def play_and_show_spectrogram(self, onset_time, measure=None, beat=None, subdiv=None):
        sr = self.sr
        duration = self.clip_duration
        offset = self.offset

        if self.model_type.get() in ["CNN","ResNet"]:
            start_time = max(onset_time - offset, 0)
            start_sample = int(start_time * sr)
            end_sample = int((start_time + duration) * sr)

            clip = np.zeros(int(duration * sr), dtype=np.float32)
            y_clip = self.y[start_sample:end_sample]
            clip[:min(len(clip), len(y_clip))] = y_clip[:min(len(clip), len(y_clip))]

            sd.play(clip, sr)

            S = librosa.feature.melspectrogram(y=clip, sr=sr, n_fft=2048, hop_length=512,
                                               win_length=2048, n_mels=128, fmin=20, fmax=20000, center=True)
            S_dB = librosa.power_to_db(S, ref=np.max)
            mel_tensor = torch.tensor(S_dB, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

            with torch.no_grad():
                logits = self.model(mel_tensor.to(self.device))
                probs = torch.sigmoid(logits).squeeze().cpu().numpy()

        else:
            sequence_duration = self.sequence_duration
            start_time = max(onset_time - sequence_duration / 2, 0)
            end_time = min(start_time + sequence_duration, self.duration)
            start_sample = int(start_time * sr)
            end_sample = int(end_time * sr)

            clip = np.zeros(int(sequence_duration * sr), dtype=np.float32)
            y_clip = self.y[start_sample:end_sample]
            clip[:min(len(clip), len(y_clip))] = y_clip[:min(len(clip), len(y_clip))]

            center_start = int((sequence_duration / 2 - duration / 2) * sr)
            center_end = int((sequence_duration / 2 + duration / 2) * sr)
            sd.play(clip[center_start:center_end], sr)

            specs = []
            times = np.linspace(start_time, start_time + sequence_duration - duration, self.sequence_length)
            for t in times:
                s_start = int((t - offset) * sr)
                s_end = int((t - offset + duration) * sr)
                s_clip = np.zeros(int(duration * sr), dtype=np.float32)
                y_s_clip = self.y[s_start:s_end] if s_start >= 0 else self.y[:s_end]
                s_clip[:min(len(s_clip), len(y_s_clip))] = y_s_clip[:min(len(s_clip), len(y_s_clip))]
                S = librosa.feature.melspectrogram(y=s_clip, sr=sr, n_fft=2048, hop_length=512,
                                                   win_length=2048, n_mels=128, fmin=20, fmax=20000, center=True)
                S_dB = librosa.power_to_db(S, ref=np.max)
                specs.append(torch.tensor(S_dB, dtype=torch.float32).unsqueeze(0))
            mel_tensor = torch.stack(specs).unsqueeze(0)

            with torch.no_grad():
                logits = self.model(mel_tensor.to(self.device))
                probs = torch.sigmoid(logits).squeeze().cpu().numpy()[self.sequence_length // 2]

            S_dB = mel_tensor[0, self.sequence_length // 2, 0].numpy()

        for widget in self.spec_frame.winfo_children():
            widget.destroy()

        fig, ax = plt.subplots(figsize=(6, 5))
        img = librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', ax=ax, fmax=20000)
        fig.colorbar(img, ax=ax)
        ax.set_title(f"Spectrograma Mel centrata pe {onset_time:.3f}s")

        active = [CLASSES[i] for i, p in enumerate(probs) if p > 0.2]
        prob_str = ", ".join(f"{CLASSES[i]}: {probs[i]:.2f}" for i in range(len(CLASSES)))

        label = tk.Label(self.spec_frame,
                         text=f"Predictii model ({self.model_type.get()}): {', '.join(active) or 'None'}\n{prob_str}",
                         font=("Arial", 12), justify="left", fg="blue")
        label.pack(pady=10)

        canvas = FigureCanvasTkAgg(fig, master=self.spec_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        if measure is not None:
            subdiv_label = tk.Label(self.spec_frame,
                                    text=f"Pozitie ritmica: masura {measure}, beat {beat}, subdiviziune {subdiv}",
                                    font=("Arial", 12), justify="left", fg="darkgreen")
            subdiv_label.pack(pady=5)

if __name__ == "__main__":
    root = tk.Tk()
    root.title("Sound Analyzer")
    root.geometry("1000x800")
    app = AnalystPage(root)
    root.mainloop()