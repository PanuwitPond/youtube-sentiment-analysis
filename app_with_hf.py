from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import joblib
import os
import numpy as np

app = Flask(__name__)
CORS(app)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tokenizer = None
model_subtask1 = None
model_subtask2 = None
label_encoder_subtask1 = None
label_encoder_subtask2 = None
MAX_LENGTH = 16

#โหลดโมเดลมาใช้ ของแอปเราคือโฟลเดอร์ saved_models 
#
def load_models(): 
    global tokenizer, model_subtask1, model_subtask2, label_encoder_subtask1, label_encoder_subtask2
    
    try:
        tokenizer = BertTokenizer.from_pretrained('saved_models/subtask1_tokenizer')
        
        model_subtask1 = BertForSequenceClassification.from_pretrained('saved_models/subtask1_model').to(device)
        model_subtask2 = BertForSequenceClassification.from_pretrained('saved_models/subtask2_model').to(device)
        
        label_encoder_subtask1 = joblib.load('saved_models/subtask1_label_encoder.pkl')
        label_encoder_subtask2 = joblib.load('saved_models/subtask2_label_encoder.pkl')
        
        print("Subtask1 classes:", label_encoder_subtask1.classes_)
        print("Subtask2 classes:", label_encoder_subtask2.classes_)
        
        model_subtask1.eval()
        model_subtask2.eval()
        
        print("Models loaded successfully")
        return True
    except Exception as e:
        print(f"Error loading models: {str(e)}")
        return False

def handle_none_value(value):
    """Handle None values and numpy types"""
    if value is None or (isinstance(value, str) and value.lower() == 'none'):
        return "None"
    if isinstance(value, (np.int32, np.int64)):
        return int(value)
    if isinstance(value, (np.float32, np.float64)):
        if np.isnan(value):
            return "None"
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return str(value)

def predict_sentiment(text, model, label_encoder):
    try:
        with torch.no_grad():
            encoding = tokenizer(
                text,
                padding='max_length',
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors='pt'
            ).to(device)
            
            outputs = model(**encoding)
            predictions = torch.argmax(outputs.logits, dim=-1)
            
            predicted_class = label_encoder.inverse_transform(predictions.cpu().numpy())[0]
            
            result = handle_none_value(predicted_class)
            
            return result
            
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        return "Error"

@app.route('/analyze_sentiment', methods=['POST'])
def analyze_sentiment():
    if request.method == 'POST':
        try:
            data = request.get_json()
            if not data or 'text' not in data:
                return jsonify({'error': 'No text provided'}), 400
            
            text = data['text']
            
            sentiment_subtask1 = predict_sentiment(text, model_subtask1, label_encoder_subtask1)
            sentiment_subtask2 = predict_sentiment(text, model_subtask2, label_encoder_subtask2)
            
            print(f"Input text: {text}")
            print(f"Subtask1 prediction: {sentiment_subtask1}")
            print(f"Subtask2 prediction: {sentiment_subtask2}")
            
            response = {
                'sentiment': {
                    'subtask1': sentiment_subtask1,
                    'subtask2': sentiment_subtask2
                }
            }
            
            return jsonify(response)
            
        except Exception as e:
            print(f"Analysis error: {str(e)}")
            return jsonify({
                'sentiment': {
                    'subtask1': 'Error',
                    'subtask2': 'Error'
                }
            })
    
    return jsonify({'error': 'Method not allowed'}), 405

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy'}), 200

if __name__ == '__main__':
    if load_models():
        app.run(host='0.0.0.0', port=5000, debug=True)  
    else:
        print("Failed to load models. Please check if model files exist in the correct location.")