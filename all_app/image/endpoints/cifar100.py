from fastapi import FastAPI, File, UploadFile, APIRouter, Depends  # FastAPI: создание API, загрузка файлов
from fastapi.responses import JSONResponse       # Возврат ответа в формате JSON
import torch                                     # PyTorch: основной модуль
import torch.nn as nn                            # Модули нейросети (слои, модели)
import torchvision.transforms as transforms      # Преобразования изображений (resize, toTensor и т.д.)
from PIL import Image                            # Работа с изображениями (открытие, преобразование)
import io
from pathlib import Path
from all_app.db.database import SessionLocal
from all_app.db.models import Cifar100
from sqlalchemy.orm import Session
import streamlit as st


class CheckImage(nn.Module):
  def __init__(self):
    super().__init__()
    self.features = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(128, 128, kernel_size=3, padding=1),nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(256, 256, kernel_size=3, padding=1),nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(256, 512, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2)
    )

    self.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Linear(512 * 2 * 2, 1024),
        nn.ReLU(),
        nn.Dropout(0,5),
        nn.Linear(1024, 100)
    )

  def forward(self, x):
    x = self.features(x)
    x = self.classifier(x)
    return x


BASE_DIR = Path(__file__).resolve().parent.parent.parent

model_cifar100 = BASE_DIR / 'model_cifar100.pth'

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CheckImage()
model.load_state_dict(torch.load(model_cifar100, map_location=device))
model.to(device)
model.eval()


train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])


image_dd = [
    "apple",
    'aquarium_fish',
    'baby',
    'bear',
    'beaver',
    'bed',
    'bee',
    'beetle',
    'bicycle',
    'bottle',
    'bowl',
    'boy',
    'bridge',
    'bus',
    'butterfly',
    'camel',
    'can',
    'castle',
    'caterpillar',
    'cattle',
    'chair',
    'chimpanzee',
    'clock',
    'cloud',
    'cockroach',
    'couch',
    'crab',
    'crocodile',
    'cup',
    'dinosaur',
    'dolphin',
    'elephant',
    'flatfish',
    'forest',
    'fox',
    'girl',
    'hamster',
    'house',
    'kangaroo',
    'keyboard',
    'lamp',
    'lawn_mower',
    'leopard',
    'lion',
    'lizard',
    'lobster',
    'man',
    'maple_tree',
    'motorcycle',
    'mountain',
    'mouse',
    'mushroom',
    'oak_tree',
    'orange',
    'orchid',
    'otter',
    'palm_tree',
    'pear',
    'pickup_truck',
    'pine_tree',
    'plain',
    'plate',
    'poppy',
    'porcupine',
    'possum',
    'rabbit',
    'raccoon',
    'ray',
    'road',
    'rocket',
    'rose',
    'sea',
    'seal',
    'shark',
    'shrew',
    'skunk',
    'skyscraper',
    'snail',
    'snake',
    'spider',
    'squirrel',
    'streetcar',
    'sunflower',
    'sweet_pepper',
    'table',
    'tank',
    'telephone',
    'television',
    'tiger',
    'tractor',
    'train',
    'trout',
    'tulip',
    'turtle',
    'wardrobe',
    'whale',
    'willow_tree',
    'wolf',
    'woman',
    'worm'
]
# uvicorn main:app --reload
router = APIRouter(prefix="/cifar100", tags=["Cifar100"])


def cifar100_streamlit():
    st.title('🌏 Define World')
    st.text('Загрузите изображение с картинами, модель попробует ее распозновать')
    file = st.file_uploader('Выберите изображение', type=['png', 'jpeg', 'jpg', 'svg'])

    if not file:
        st.warning('Выберите правильный изображение')

    else:
        st.image(file)
        if st.button('Распознать'):
            try:
                image_bytes = file.read()
                image = Image.open(io.BytesIO(image_bytes))
                image = train_transform(image).unsqueeze(0).to(device)

                with torch.no_grad():
                    outputs = model(image)
                    predicted = torch.argmax(outputs, dim=1).item()
                    label = image_dd[predicted]
                db: Session = next(get_db())
                cifar100_db = Cifar100(
                    image=file.name,
                    label=label
                )

                db.add(cifar100_db)
                db.commit()
                db.refresh(cifar100_db)

                st.success({'answer_class': label})


            except Exception as e:
                return JSONResponse(status_code=400, content={"error": str(e)})

# @router.post("/predict")
# async def predict(file: UploadFile = File(...), db: Session = Depends(get_db)):
#     try:
#         image_bytes = await file.read()
#         image = Image.open(io.BytesIO(image_bytes))
#         image = train_transform(image).unsqueeze(0).to(device)
#
#         with torch.no_grad():
#             outputs = model(image)
#             predicted = torch.argmax(outputs, dim=1).item()
#             label = image_dd[predicted]
#         db: Session = next(get_db())
#         cifar100_db = Cifar100(
#             image=file.filename,
#             label=label
#         )
#
#         db.add(cifar100_db)
#         db.commit()
#         db.refresh(cifar100_db)
#
#         return {'answer_class': label}
#
#
#     except Exception as e:
#         return JSONResponse(status_code=400, content={"error": str(e)})
#
