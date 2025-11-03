import io
from fastapi import APIRouter
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from pathlib import Path
from starlette.responses import JSONResponse
from all_app.db.database import SessionLocal
from all_app.db.models import MyImages
from sqlalchemy.orm import Session
import streamlit as st


class CheckImage(nn.Module):
  def __init__(self):
    super().__init__()
    self.block1 = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((64, 64)),

        nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((32, 32)),

        nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((16, 16)),

        nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(256, 512, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((8, 8)),
    )

    self.block2 = nn.Sequential(
        nn.Flatten(),
        nn.Linear(512 *8*8, 1024),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(1024, 208)
    )

  def forward(self, x):
    x = self.block1(x)
    x = self.block2(x)
    return x

model = CheckImage()

BASE_DIR = Path(__file__).resolve().parent.parent.parent
model_fashion = BASE_DIR / 'model_my_images.pth'
label_my_images = BASE_DIR / 'label_my_images.pth'


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

label_my = torch.load(label_my_images)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.load_state_dict(torch.load(model_fashion, map_location=device))
model.to(device)
model.eval()

router = APIRouter(prefix="/my_images", tags=["Images"])


transform = transforms.Compose([
    transforms.Resize((100, 100)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])


def my_images_streamlit():
    st.title('🖼️ Imeges')
    st.text('Загрузите изображение и модель попробует его распознать')
    file = st.file_uploader('Выберите изображение', type=['png', 'jpeg', 'jpg', 'svg'])

    if file is not None:
        st.image(file, use_column_width=True)

        if st.button('Распознать'):
            try:
                # Преобразуем изображение
                image_bytes = file.read()
                img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
                image = transform(img).unsqueeze(0).to(device)

                # Предсказание
                with torch.no_grad():
                    outputs = model(image)
                    predicted = torch.argmax(outputs, dim=1).item()
                    label = label_my[predicted]

                # Сохраняем в базу
                db: Session = next(get_db())
                my_image_db = MyImages(image=file.name, label=label)
                db.add(my_image_db)
                db.commit()
                db.refresh(my_image_db)

                st.success(f'Распознанный класс: {label}')

            except Exception as e:
                st.error(f'Произошла ошибка: {e}')

    else:
        st.warning('Выберите изображение')
