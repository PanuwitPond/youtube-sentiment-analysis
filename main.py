

import torch
import joblib
import os
from transformers import BertForSequenceClassification, BertTokenizer

# โหลดโมเดล, label encoders ที่บันทึกไว้
model_dir = 'EX/'  # โฟลเดอร์ที่เก็บโมเดล

# โหลด label encoders
label_encoder_subtask1 = joblib.load(os.path.join(model_dir, 'label_encoder_subtask1.pkl'))
label_encoder_subtask2 = joblib.load(os.path.join(model_dir, 'label_encoder_subtask2.pkl'))

# โหลดโมเดลสำหรับแต่ละ subtask
model_subtask1 = BertForSequenceClassification.from_pretrained("bert-base-multilingual-cased", num_labels=len(label_encoder_subtask1.classes_))
model_subtask1.load_state_dict(torch.load(os.path.join(model_dir, 'saved_model.pt')))
model_subtask1.eval()  # ตั้งค่าโมเดลให้อยู่ในโหมดทำนาย

model_subtask2 = BertForSequenceClassification.from_pretrained("bert-base-multilingual-cased", num_labels=len(label_encoder_subtask2.classes_))
model_subtask2.load_state_dict(torch.load(os.path.join(model_dir, 'saved_model.pt')))
model_subtask2.eval()  # ตั้งค่าโมเดลให้อยู่ในโหมดทำนาย

# โหลด tokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-multilingual-cased")

# ฟังก์ชันเพื่อทำนายผลสำหรับทั้งสอง subtasks
def predict_sentiment(text):
    # แปลงข้อความใหม่ด้วย tokenizer
    encoding = tokenizer(text, padding='max_length', truncation=True, return_tensors='pt', max_length=128)

    input_ids = encoding['input_ids']
    attention_mask = encoding['attention_mask']

    # ทำนายผลด้วยโมเดลสำหรับ subtask 1
    with torch.no_grad():
        outputs_subtask1 = model_subtask1(input_ids, attention_mask=attention_mask)
        logits_subtask1 = outputs_subtask1.logits
        predictions_subtask1 = torch.argmax(logits_subtask1, dim=-1)

    # ทำนายผลด้วยโมเดลสำหรับ subtask 2
    with torch.no_grad():
        outputs_subtask2 = model_subtask2(input_ids, attention_mask=attention_mask)
        logits_subtask2 = outputs_subtask2.logits
        predictions_subtask2 = torch.argmax(logits_subtask2, dim=-1)

    # แปลงค่าผลลัพธ์กลับเป็น label ที่มีความหมาย
    sentiment = label_encoder_subtask1.inverse_transform(predictions_subtask1.cpu().numpy())[0]
    category = label_encoder_subtask2.inverse_transform(predictions_subtask2.cpu().numpy())[0]

    return {
        'Sentiment': sentiment,
        'Category': category
    }

# ทดสอบด้วยข้อความใหม่
if __name__ == "__main__":
    user_input = input("Enter a comment: ")  # รับความคิดเห็นจากผู้ใช้
    result = predict_sentiment(user_input)
    print(f"Sentiment: {result['Sentiment']}")
    print(f"Category: {result['Category']}")
