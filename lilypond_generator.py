import os
import numpy as np
import subprocess
from tkinter import messagebox
import shutil

CLASSES = ['KD', 'SD', 'HH', 'TT', 'CY', 'OT']
LILYPOND_MAP = {
    'KD': 'bd',
    'SD': 'sn',
    'HH': 'hh',
    'TT': 'tomml',
    'CY': 'cymc',
    'OT': 'cb'
}

class LilypondGenerator:
    def __init__(self, onset_times, downbeat_times, beat_times, predictions, audio_file_path, tempo):
        self.onset_times = onset_times
        self.downbeat_times = downbeat_times
        self.beat_times = beat_times
        self.predictions = predictions
        self.audio_file_path = audio_file_path
        self.tempo = tempo
        self.beats_per_bar = 4
        self.subdivisions_per_beat = 4
        self.tolerance_ms = 40

    def get_measure_index(self, onset_time):
        for i in range(len(self.downbeat_times) - 1):
            if self.downbeat_times[i] <= onset_time < self.downbeat_times[i + 1]:
                return i
        if onset_time >= self.downbeat_times[-1]:
            return len(self.downbeat_times) - 1
        return None

    def snap_onset_to_subdivision(self, onset_time, measure_start):
        beat_duration = 60.0 / self.tempo
        subdiv_duration = beat_duration / self.subdivisions_per_beat
        total_subdivs = self.beats_per_bar * self.subdivisions_per_beat

        for i in range(total_subdivs):
            subdiv_time = measure_start + i * subdiv_duration
            if abs(onset_time - subdiv_time) <= self.tolerance_ms / 1000.0:
                beat_idx = i // self.subdivisions_per_beat
                subdiv_idx = i % self.subdivisions_per_beat
                return beat_idx, subdiv_idx
        return None

    def get_position_in_measure(self, onset_time, measure_index):
        start = self.downbeat_times[measure_index]
        end = self.downbeat_times[measure_index + 1] if measure_index + 1 < len(self.downbeat_times) else start + (60 / self.tempo * 4)
        duration = end - start
        time_in_measure = onset_time - start
        beat_duration = duration / self.beats_per_bar
        subdiv_duration = beat_duration / self.subdivisions_per_beat

        beat_idx = int(time_in_measure // beat_duration)
        beat_idx = min(beat_idx, self.beats_per_bar - 1)
        time_in_beat = time_in_measure - beat_idx * beat_duration
        subdiv_idx = int(round(time_in_beat / subdiv_duration))
        subdiv_idx = max(0, min(subdiv_idx, self.subdivisions_per_beat - 1))

        return beat_idx, subdiv_idx

    def compress_beat(self, beat_notes):
        result = []
        i = 0
        while i < len(beat_notes):
            current = beat_notes[i]
            if current == 'r16':
                rest_count = 1
                while i + rest_count < len(beat_notes) and beat_notes[i + rest_count] == 'r16':
                    rest_count += 1

                if rest_count >= 4:
                    result.append('r4')
                    i += 4
                elif rest_count == 3:
                    result.append('r8.')
                    i += 3
                elif rest_count == 2:
                    result.append('r8')
                    i += 2
                else:
                    result.append('r16')
                    i += 1
            else:
                rest_count = 0
                while i + 1 + rest_count < len(beat_notes) and beat_notes[i + 1 + rest_count] == 'r16':
                    rest_count += 1

                base_note = current.replace('16', '')
                if rest_count >= 3:
                    result.append(f"{base_note}4")
                    i += 4
                elif rest_count == 2:
                    result.append(f"{base_note}8.")
                    i += 3
                elif rest_count == 1:
                    result.append(f"{base_note}8")
                    i += 2
                else:
                    result.append(f"{base_note}16")
                    i += 1
        return result

    def generate_score(self):
        if self.onset_times is None or len(self.onset_times) == 0 or \
                self.predictions is None or len(self.predictions) == 0 or \
                self.downbeat_times is None or len(self.downbeat_times) == 0:
            messagebox.showerror("Eroare", "Date insuficiente pentru generarea partituri!")
            return

        lily_content = [
            r'\version "2.24.0"',
            r'''\header {
  title = "Generated Drum Score"
  composer = "AI Music Analyzer"
}''',
            r'''\score {
  \new DrumStaff \with {
    \override StaffSymbol.line-count = #5
    drumStyleTable = #weinberg-drums-style
  }
  \drummode {
''',
            r'    \time 4/4',
            rf'    \tempo 4 = {int(self.tempo)}'
        ]

        measures = {}
        for onset in self.onset_times:
            if onset not in self.predictions or onset < self.downbeat_times[0]:
                continue

            filtered_predictions = [(cls, prob) for cls, prob in self.predictions[onset] if prob >= 0.1]
            if not filtered_predictions:
                continue

            instruments = [LILYPOND_MAP[cls] for cls, _ in filtered_predictions[:2]]
            note = f"<{' '.join(instruments)}>16" if len(instruments) > 1 else f"{instruments[0]}16"

            measure_idx = self.get_measure_index(onset)
            if measure_idx is None:
                continue

            measure_start = self.downbeat_times[measure_idx]
            snapped = self.snap_onset_to_subdivision(onset, measure_start)

            if snapped:
                beat_idx, subdiv_idx = snapped
            else:
                beat_idx, subdiv_idx = self.get_position_in_measure(onset, measure_idx)

            pos = beat_idx * self.subdivisions_per_beat + subdiv_idx

            if measure_idx not in measures:
                measures[measure_idx] = [[] for _ in range(self.beats_per_bar * self.subdivisions_per_beat)]

            measures[measure_idx][pos].append(note)

        max_measure = max(measures.keys()) if measures else -1
        for m in range(max_measure + 1):
            raw_notes = measures.get(m, [[] for _ in range(self.beats_per_bar * self.subdivisions_per_beat)])
            flattened = []
            for group in raw_notes:
                if not group:
                    flattened.append("r16")
                else:
                    instruments = []
                    for item in group:
                        if item.startswith("<"):
                            instr = item.strip('<>16').split()
                            instruments.extend(instr)
                        else:
                            instruments.append(item.replace('16', ''))
                    joined = sorted(set(instruments))
                    flattened.append(f"<{' '.join(joined)}>16")

            compressed = self.compress_beat(flattened)
            lily_content.append("    " + ' '.join(compressed) + " |")

        lily_content.extend([r'  }', r'}', r'\layout {}', r'\midi {}'])

        output_ly_path = os.path.splitext(self.audio_file_path)[0] + "_score.ly"
        try:
            with open(output_ly_path, 'w', encoding='utf-8') as f:
                f.write("\n".join(lily_content))
        except Exception as e:
            messagebox.showerror("Eroare", f"Nu s-a putut salva fisierul LilyPond: {e}")
            return None

        if not shutil.which("lilypond"):
            messagebox.showerror("Eroare", "LilyPond nu este instalat sau nu este in PATH. Instaleaza-l de la http://lilypond.org.")
            return output_ly_path

        output_pdf_path = os.path.splitext(self.audio_file_path)[0] + "_score.pdf"
        try:
            subprocess.run(["lilypond", "-o", os.path.splitext(output_ly_path)[0], output_ly_path],
                           capture_output=True, text=True, check=True)
            if os.path.exists(output_pdf_path):
                messagebox.showinfo("Succes", f"Partitura PDF salvata in {output_pdf_path}")
                return output_pdf_path
            else:
                messagebox.showerror("Eroare", "Compilarea LilyPond a esuat: fisierul PDF nu a fost generat.")
                return output_ly_path
        except subprocess.CalledProcessError as e:
            messagebox.showerror("Eroare", f"Eroare la compilarea LilyPond:\n{e.stderr}")
            return output_ly_path
