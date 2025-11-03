import io
import torch
from fastapi import FastAPI, UploadFile, File, APIRouter, Depends
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from pathlib import Path
from all_app.db.database import SessionLocal
from all_app.db.models import Fashion
from sqlalchemy.orm import Session
import streamlit as st


class FashionCNN(nn.Module):
  def __init__(self):
    super().__init__()
    self.conv_block = nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Dropout(0.25),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Dropout(0.25),
    )
    self.fc = nn.Sequential(
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 128),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(128, 10),
    )

  def forward(self, x):
    x = self.conv_block(x)
    x = self.fc(x)
    return x

model = FashionCNN()

BASE_DIR = Path(__file__).resolve().parent.parent.parent

model_fashion = BASE_DIR / 'model_fashion.pth'

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.load_state_dict(torch.load(model_fashion, map_location=device))
model.to(device)
model.eval()

router = APIRouter(prefix="/fashion", tags=["Fashion"])

transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

def fashion_streamlit():
    st.title('🌏 Define Clothes')
    st.text('Загрузите изображение с одеждами, модель попробует ее распозновать')
    file = st.file_uploader('Выберите изображение', type=['png', 'jpeg', 'jpg', 'svg'])

    if not file:
        st.warning('Выберите правильный изображение')

    else:
        st.image(file)
        if st.button('Распознать'):
            try:
                image_data = file.read()
                img = Image.open(io.BytesIO(image_data))
                image_tensor = transform(img).unsqueeze(0).to(device)

                with torch.no_grad():
                    y_pred = model(image_tensor)
                    predicted = y_pred.argmax(dim=1).item()
                    predicted_class = class_names[predicted]
                db: Session = next(get_db())
                fashion_db = Fashion(
                    image=file.name,
                    label=predicted_class
                )

                db.add(fashion_db)
                db.commit()
                db.refresh(fashion_db)

                st.success({'answer_class': predicted_class})

            except Exception as e:
                return {'Error': str(e)}
#
# @router.post('/predict')
# async def predict(file: UploadFile = File(...), db: Session = Depends(get_db)):
#     try:
#         image_data = await file.read()
#         img = Image.open(io.BytesIO(image_data))
#         image_tensor = transform(img).unsqueeze(0).to(device)
#
#         with torch.no_grad():
#             y_pred = model(image_tensor)
#             predicted = y_pred.argmax(dim=1).item()
#             predicted_class = class_names[predicted]
#         fashion_db = Fashion(
#             image=file.filename,
#             label=predicted_class
#         )
#
#         db.add(fashion_db)
#         db.commit()
#         db.refresh(fashion_db)
#
#         return {'answer_class': predicted_class}
#
#     except Exception as e:
#         return {'Error': str(e)}
#
# if __name__ == '__main__':
#     uvicorn.run(check_fashion_app, host='127.0.0.1', port=8000)

