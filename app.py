from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import joblib
import os
import json
import numpy as np
from huggingface_hub import hf_hub_download

app = Flask(__name__)
CORS(app)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tokenizer = None
model_subtask1 = None
model_subtask2 = None
label_encoder_subtask1 = None
label_encoder_subtask2 = None
MAX_LENGTH = 16

def load_models():
    global tokenizer, model_subtask1, model_subtask2, label_encoder_subtask1, label_encoder_subtask2
    
    # ลองโหลดจาก Hugging Face Hub ก่อน
    try:
        print("📥 Loading models from Hugging Face Hub...")
        
        # อ่าน config file ถ้ามี
        if os.path.exists('hf_config.json'):
            with open('hf_config.json', 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            model1_name = config['huggingface_models']['subtask1']
            model2_name = config['huggingface_models']['subtask2']
            
            print(f"   - Subtask1: {model1_name}")
            print(f"   - Subtask2: {model2_name}")
        else:
            # ใช้ชื่อ default (แก้ไขตรงนี้ตาม username ของคุณ)
            model1_name = "MrPanuwit/thai-youtube-sentiment-subtask1"
            model2_name = "MrPanuwit/thai-youtube-sentiment-subtask2"
            print("⚠️  Warning: Using default model names")
        
        # Load tokenizer (ใช้จาก model1)
        tokenizer = BertTokenizer.from_pretrained(model1_name)
        print("✅ Tokenizer loaded from Hugging Face Hub")
        
        # Load models
        model_subtask1 = BertForSequenceClassification.from_pretrained(model1_name).to(device)
        model_subtask2 = BertForSequenceClassification.from_pretrained(model2_name).to(device)
        print("✅ Models loaded from Hugging Face Hub")
        
        # Load label encoders
        label_encoder_path1 = hf_hub_download(repo_id=model1_name, filename="label_encoder.pkl")
        label_encoder_path2 = hf_hub_download(repo_id=model2_name, filename="label_encoder.pkl")
        
        label_encoder_subtask1 = joblib.load(label_encoder_path1)
        label_encoder_subtask2 = joblib.load(label_encoder_path2)
        print("✅ Label encoders loaded from Hugging Face Hub")
        
        # Print unique classes for debugging
        print("Subtask1 classes:", label_encoder_subtask1.classes_)
        print("Subtask2 classes:", label_encoder_subtask2.classes_)
        
        # Set models to evaluation mode
        model_subtask1.eval()
        model_subtask2.eval()
        
        print("🎉 All models loaded successfully from Hugging Face Hub!")
        return True
        
    except Exception as e:
        print(f"❌ Error loading models from Hugging Face Hub: {str(e)}")
        print("💡 Falling back to local models...")
        
        # Fallback: โหลดจาก local files (โค้ดเดิม)
        try:
            print("📁 Loading models from local files...")
            
            # Load tokenizer
            tokenizer = BertTokenizer.from_pretrained('saved_models/subtask1_tokenizer')
            
            # Load models
            model_subtask1 = BertForSequenceClassification.from_pretrained('saved_models/subtask1_model').to(device)
            model_subtask2 = BertForSequenceClassification.from_pretrained('saved_models/subtask2_model').to(device)
            
            # Load label encoders
            label_encoder_subtask1 = joblib.load('saved_models/subtask1_label_encoder.pkl')
            label_encoder_subtask2 = joblib.load('saved_models/subtask2_label_encoder.pkl')
            
            # Print unique classes for debugging
            print("Subtask1 classes:", label_encoder_subtask1.classes_)
            print("Subtask2 classes:", label_encoder_subtask2.classes_)
            
            # Set models to evaluation mode
            model_subtask1.eval()
            model_subtask2.eval()
            
            print("✅ Local models loaded successfully")
            return True
            
        except Exception as e:
            print(f"❌ Error loading local models: {str(e)}")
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
            
            # Get the predicted class
            predicted_class = label_encoder.inverse_transform(predictions.cpu().numpy())[0]
            
            # Handle the predicted class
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
            
            # Get predictions
            sentiment_subtask1 = predict_sentiment(text, model_subtask1, label_encoder_subtask1)
            sentiment_subtask2 = predict_sentiment(text, model_subtask2, label_encoder_subtask2)
            
            # Print debug information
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
    """ตรวจสอบสถานะ API"""
    model_source = "Hugging Face Hub" if os.path.exists('hf_config.json') else "Local files"
    return jsonify({
        'status': 'healthy',
        'model_source': model_source,
        'device': str(device)
    }), 200

@app.route('/model_info', methods=['GET'])
def model_info():
    """แสดงข้อมูลโมเดล"""
    try:
        if os.path.exists('hf_config.json'):
            with open('hf_config.json', 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            return jsonify({
                'models': config['huggingface_models'],
                'subtask1_classes': label_encoder_subtask1.classes_.tolist() if label_encoder_subtask1 else [],
                'subtask2_classes': label_encoder_subtask2.classes_.tolist() if label_encoder_subtask2 else [],
                'device': str(device)
            })
        else:
            return jsonify({
                'message': 'Using local models',
                'subtask1_classes': label_encoder_subtask1.classes_.tolist() if label_encoder_subtask1 else [],
                'subtask2_classes': label_encoder_subtask2.classes_.tolist() if label_encoder_subtask2 else [],
                'device': str(device)
            })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    if load_models():
        print("🎉 Application ready!")
        app.run(host='0.0.0.0', port=5000, debug=True)  # Set debug=True for development
    else:
        print("💥 Failed to load models. Please check if model files exist in the correct location.")
        print("📝 To use Hugging Face models:")
        print("   1. Make sure hf_config.json exists")
        print("   2. Or place your models in 'saved_models/' directory")
        print("   3. Restart the application")