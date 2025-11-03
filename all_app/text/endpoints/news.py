from fastapi import FastAPI, APIRouter, Depends
import torch
import torch.nn as nn
import uvicorn
from pydantic import  BaseModel
from torchtext.data.utils import get_tokenizer
from googletrans import Translator
from pathlib import Path
from all_app.db.database import SessionLocal
from all_app.db.models import News
from sqlalchemy.orm import Session
import streamlit as st
import asyncio




class_name = {
    0 :'World',
    1 :'Sports',
    2 :'Business',
    3 :'Sci/Tech'
}


class CheckNews(nn.Module):
  def __init__(self, vocab_size):
    super().__init__()
    self.emb = nn.Embedding(vocab_size, 64)
    self.lstm = nn.LSTM(64, 128, batch_first=True)
    self.lin = nn.Linear(128, 4)

  def forward(self, x):
    x = self.emb(x)
    _, (x, _) = self.lstm(x)
    x = x[-1]
    x = self.lin(x)
    return x

BASE_DIR = Path(__file__).resolve().parent.parent.parent

vocab_news = BASE_DIR / 'vocab_news.pth'
model_news = BASE_DIR / 'model_news.pth'

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


vocab = torch.load(vocab_news)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CheckNews(len(vocab))
model.load_state_dict(torch.load(model_news, map_location=device))
model.to(device)
model.eval()


router = APIRouter(prefix="/news", tags=["News"])
translator = Translator()

tokenizer = get_tokenizer('basic_english')

def change_word(text):
    return [vocab[i] for i in tokenizer(text)]

class TextSchema(BaseModel):
    text: str

def news_streamlit():
    st.title('📰 AG News Text Classifier')
    st.text('Введите текст новости (на любом языке), и модель определит её категорию.')
    text = st.text_area('✍️ Введите текст новости: ')

    if not text:
        st.info('Напишите текст')
    else:
        if st.button('🔍 Классифицировать'):
            translated = asyncio.run(translator.translate(text, dest='en'))
            translated_text = translated.text
            num_text = torch.tensor(change_word(translated_text)).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model(num_text)
                result = torch.argmax(pred, dim=1).item()
                pred_class = class_name[result]
            db: Session = next(get_db())
            news_db = News(
                text=text,
                label=pred_class
            )

            db.add(news_db)
            db.commit()
            db.refresh(news_db)

            st.success(f'class: {class_name[result]}')
            st.caption(f"🌐 Переведённый текст: {translated_text}")
#
# @router.post('/predict')
# async def check_text(text: TextSchema, db: Session = Depends(get_db)):
#     translated = await translator.translate(text.text, dest='en')
#     translated_text = translated.text
#     num_text = torch.tensor(change_word(translated_text)).unsqueeze(0).to(device)
#     with torch.no_grad():
#         pred = model(num_text)
#         result = torch.argmax(pred, dim=1).item()
#         pred_class = class_name[result]
#     news_db = News(
#         text=text.text,
#         label=pred_class
#     )
#
#     db.add(news_db)
#     db.commit()
#     db.refresh(news_db)
#
#     return {'class': pred_class}
#
#

# if __name__ == '__main__':
#     uvicorn.run(news_app, host='127.0.0.1', port=8000)