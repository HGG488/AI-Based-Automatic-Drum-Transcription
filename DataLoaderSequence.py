import os
import torch
import librosa
import numpy as np
from torch.utils.data import Dataset
from collections import defaultdict
import xml.etree.ElementTree as ET
from pathlib import Path

CLASSES = ['KD', 'SD', 'HH', 'TT', 'CY', 'OT']
CLASS2IDX = {cls: i for i, cls in enumerate(CLASSES)}

class CombinedDrumsSequenceDataset(Dataset):
    def __init__(
        self, mdb_audio_dir, mdb_annotation_dir, idmt_root,
        sr=44100, clip_duration=0.15, offset=0.025,
        n_fft=2048, hop_length=512, n_mels=128, fmin=20, fmax=20000
    ):
        self.sequences = []
        self.sr = sr
        self.clip_duration = clip_duration
        self.offset = offset
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax

        self.process_mdb_drums(mdb_audio_dir, mdb_annotation_dir)
        self.process_idmt(idmt_root)

    def process_mdb_drums(self, audio_dir, annotation_dir):
        for filename in os.listdir(audio_dir):
            if not filename.endswith("_Drum.wav"):
                continue

            song_name = filename.replace("_Drum.wav", "")
            wav_path = os.path.join(audio_dir, filename)
            label_path = os.path.join(annotation_dir, f"{song_name}_class.txt")

            if not os.path.exists(label_path):
                print(f"Anotarea {label_path} nu exista. Se sare peste.")
                continue

            events = defaultdict(list)
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 2:
                        continue
                    onset_time = float(parts[0])
                    label = parts[1]
                    if label in CLASS2IDX:
                        events[onset_time].append(label)

            if not events:
                print(f"Melodia {wav_path} nu are onset-uri valide. Se sare peste.")
                continue

            specs = []
            labels = []
            for onset_time, drum_labels in sorted(events.items()):
                start_time = max(0.0, onset_time - self.offset)
                start_sample = int(start_time * self.sr)
                end_sample = int((start_time + self.clip_duration) * self.sr)

                y, _ = librosa.load(wav_path, sr=self.sr)
                clip = np.zeros(int(self.clip_duration * self.sr), dtype=np.float32)
                y_clip = y[start_sample:end_sample]
                clip[:min(len(clip), len(y_clip))] = y_clip[:min(len(clip), len(y_clip))]

                mel = librosa.feature.melspectrogram(
                    y=clip,
                    sr=self.sr,
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                    win_length=self.n_fft,
                    n_mels=self.n_mels,
                    fmin=self.fmin,
                    fmax=self.fmax
                )
                mel_db = librosa.power_to_db(mel, ref=np.max)
                mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0)

                label_vec = torch.zeros(len(CLASSES), dtype=torch.float32)
                for lbl in drum_labels:
                    label_vec[CLASS2IDX[lbl]] = 1.0

                specs.append(mel_tensor)
                labels.append(label_vec)

            if specs:
                self.sequences.append((torch.stack(specs), torch.stack(labels)))
                print(f"Adăugat MDB Drums: {wav_path}, {len(specs)} spectrograme")

    def process_idmt(self, idmt_root):
        audio_dir = Path(idmt_root) / 'audio'
        xml_dir = Path(idmt_root) / 'annotation_xml'

        for xml_file in xml_dir.glob('*.xml'):
            xml_path = str(xml_file)
            wav_name = xml_file.stem + '.wav'
            wav_path = audio_dir / wav_name

            if not wav_path.exists():
                print(f"Fisierul WAV {wav_path} nu exista. Se sare peste.")
                continue

            tree = ET.parse(xml_path)
            root = tree.getroot()
            events = defaultdict(list)
            for event in root.findall('.//event'):
                onset = float(event.find('onsetSec').text)
                instrument = event.find('instrument').text
                if instrument in ['HH', 'KD', 'SD']:
                    events[onset].append(instrument)

            if not events:
                print(f"Melodia {wav_path} nu are onset-uri valide. Se sare peste.")
                continue

            specs = []
            labels = []
            for onset_time, instruments in sorted(events.items()):
                start_time = max(0.0, onset_time - self.offset)
                start_sample = int(start_time * self.sr)
                end_sample = int((start_time + self.clip_duration) * self.sr)

                y, _ = librosa.load(wav_path, sr=self.sr)
                clip = np.zeros(int(self.clip_duration * self.sr), dtype=np.float32)
                y_clip = y[start_sample:end_sample]
                clip[:min(len(clip), len(y_clip))] = y_clip[:min(len(clip), len(y_clip))]

                mel = librosa.feature.melspectrogram(
                    y=clip,
                    sr=self.sr,
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                    win_length=self.n_fft,
                    n_mels=self.n_mels,
                    fmin=self.fmin,
                    fmax=self.fmax
                )
                mel_db = librosa.power_to_db(mel, ref=np.max)
                mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0)

                label_vec = torch.zeros(len(CLASSES), dtype=torch.float32)
                for instr in instruments:
                    if instr in CLASS2IDX:
                        label_vec[CLASS2IDX[instr]] = 1.0

                specs.append(mel_tensor)
                labels.append(label_vec)

            if specs:
                self.sequences.append((torch.stack(specs), torch.stack(labels)))
                print(f"Adaugat IDMT-SMT-DRUMS-V2: {wav_path}, {len(specs)} spectrograme")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx]