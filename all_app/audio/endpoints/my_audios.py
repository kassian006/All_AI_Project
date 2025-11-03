from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, APIRouter
import uvicorn
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchaudio import transforms
import io
import soundfile as sf
from pathlib import Path
from all_app.db.database import SessionLocal
from all_app.db.models import Speech
from sqlalchemy.orm import Session
import streamlit as st
from audio_recorder_streamlit import audio_recorder


class MyAudioCars(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((16, 16)),

        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((8, 8)),

        nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((4, 4)),
    )

    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(256*4*4, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, len(labels))
    )

  def forward(self, x):
    x = x.unsqueeze(1)
    x = self.first(x)
    x = self.second(x)
    return x


BASE_DIR = Path(__file__).resolve().parent.parent.parent

label_my_audio = BASE_DIR / 'label_my_audio.pth'
model_my_audio = BASE_DIR / 'model_my_audio1.pth'

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

labels = torch.load(label_my_audio)
index_to_label = {ind: lab for ind, lab in enumerate(labels)}
model = MyAudioCars()
model.load_state_dict(torch.load(model_my_audio, map_location=device))
model.to(device)
model.eval()

transform = transforms.MelSpectrogram(
    sample_rate = 22050,
    n_mels = 64
)

max_len = 500


def change_audio(waveform, sample_rate):
    if len(waveform.shape) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sample_rate != 22050:
        new_sr = transforms.Resample(orig_freq=sample_rate, new_freq=22050)
        waveform = new_sr(torch.tensor(waveform))

    spec = transform(waveform).squeeze(0)

    if spec.shape[1] > max_len:
        spec = spec[:, :max_len]
    if spec.shape[1] < max_len:
        count_len = max_len - spec.shape[1]
        spec = F.pad(spec, (0, count_len))

    return spec


router = APIRouter(prefix="/my_audio", tags=["Cars"])
def my_audio_streamlit():
    st.set_page_config(page_title="🚘 Cars Recognizer", page_icon="🛻", layout="centered")

    st.markdown("""
    <style>
    div[data-testid="stRadio"] > label > div {
        display: flex;
        gap: 12px;
        justify-content: center;
    }
    div[data-testid="stRadio"] label {
        background-color: #1e1e1e;
        border: 1px solid #333;
        padding: 10px 20px;
        border-radius: 12px;
        cursor: pointer;
        transition: 0.3s ease;
    }
    div[data-testid="stRadio"] label:hover {
        background-color: #292929;
        border-color: #00d4ff;
    }
    div[data-testid="stRadio"] label:has(input:checked) {
        background: linear-gradient(90deg, #00c6ff, #0072ff);
        color: white !important;
        border-color: transparent;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("<h1 style='text-align:center;color:#00d4ff'>🎙 Распознавание машин</h1>", unsafe_allow_html=True)

    option = st.radio(
        "Выберите способ ввода:",
        ["📁 Загрузить файл", "🎤 Диктовать голосом"],
        horizontal=True
    )
    st.divider()

    audio_bytes = None

    if option == "📁 Загрузить файл":
        file = st.file_uploader("Выберите аудиофайл (.wav)", type=["wav"])
        if file:
            audio_bytes = file.read()
            st.audio(audio_bytes, format="audio/wav")

    elif option == "🎤 Диктовать голосом":
        st.info("🎧 Нажмите, чтобы записать голос, и скажите Машину...")
        audio_value = st.audio_input("Запись голоса", sample_rate=48000)
        if audio_value:
            audio_bytes = audio_value.read()
            st.audio(audio_bytes, format="audio/wav")

    if st.button("Распознать"):
        if not audio_bytes:
            st.warning("Пожалуйста, загрузите или запишите аудио!")
        else:
            wf, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
            wf = torch.tensor(wf).T

            spec = change_audio(wf, sr).unsqueeze(0).to(device)
            with torch.no_grad():
                y_pred = model(spec)
                pred_ind = torch.argmax(y_pred, dim=1).item()
                pred_class = index_to_label[pred_ind]

            db: Session = next(get_db())
            speech_db = Speech(audio=audio_bytes, label=pred_class)
            db.add(speech_db)
            db.commit()
            db.refresh(speech_db)

            st.success({'answer_class': pred_class})
