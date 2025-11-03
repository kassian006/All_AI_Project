from fastapi import APIRouter
import torch
import torch.nn as nn
from torchtext.data.utils import get_tokenizer
from pathlib import Path
from all_app.db.database import SessionLocal
from all_app.db.models import News
from sqlalchemy.orm import Session
import streamlit as st

class_name = ['swift', 'Go', 'JavaScript', 'C++']

BASE_DIR = Path(__file__).resolve().parent.parent.parent
label_my_code = BASE_DIR / 'label_my_code.pth'
model_my_code = BASE_DIR / 'model_my_code.pth'


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class CheckCode(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 64)
        self.lstm = nn.LSTM(64, 128, batch_first=True)
        self.lin = nn.Linear(128, len(class_name))

    def forward(self, x):
        x = self.emb(x)
        _, (x, _) = self.lstm(x)
        x = x[-1]
        x = self.lin(x)
        return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

vocab = torch.load(BASE_DIR / 'vocab_my_code.pth')
model = CheckCode(len(vocab))
model.load_state_dict(torch.load(model_my_code, map_location=device))
model.to(device)
model.eval()

tokenizer = get_tokenizer('basic_english')

router = APIRouter(prefix="/Code", tags=["Code"])

def change_word(text):
    return [vocab[i] for i in tokenizer(text)]

def my_code_streamlit():
    st.title('💻 Code Text Classifier')
    st.text('Введите код (на любом языке программирования), и модель определит её категорию.')

    text = st.text_area('✍️ Введите код:')

    if not text:
        st.info('Напишите код')
        return

    if st.button('🔍 Классифицировать'):
        num_text = torch.tensor(change_word(text)).unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(num_text)
            result = torch.argmax(pred, dim=1).item()
            pred_class = class_name[result]

        db: Session = next(get_db())
        news_db = News(text=text, label=pred_class)

        db.add(news_db)
        db.commit()
        db.refresh(news_db)

        st.success(f'🧠 Предсказанный язык: {pred_class}')
