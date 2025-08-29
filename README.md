# Thai YouTube Comment Sentiment Analysis 🇹🇭

A web application for analyzing sentiment of Thai YouTube comments using BERT-based machine learning models. The system provides dual sentiment analysis with an intuitive web interface.

## Features

- **YouTube Integration**: Extract comments directly from YouTube videos
- **Dual Sentiment Analysis**:
  - **Subtask 1**: Sentiment classification (positive, negative, neutral)
  - **Subtask 2**: Comment categorization (complaint, compliment, general)
- **Real-time Web Interface**: User-friendly interface with pagination
- **RESTful API**: Easy integration with other applications
- **Cloud-powered Models**: Models hosted on Hugging Face Hub

## Pre-trained Models

The trained BERT models are publicly available on Hugging Face Hub:

- **Subtask 1 Model**: [MrPanuwit/thai-youtube-sentiment-subtask1](https://huggingface.co/MrPanuwit/thai-youtube-sentiment-subtask1)
- **Subtask 2 Model**: [MrPanuwit/thai-youtube-sentiment-subtask2](https://huggingface.co/MrPanuwit/thai-youtube-sentiment-subtask2)

## Quick Start

### Prerequisites
- Python 3.11+
- YouTube Data API Key
- Internet connection (for model downloads)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/thai-youtube-sentiment
   cd thai-youtube-sentiment
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   ```bash
   # Create .env file
   echo "YOUTUBE_API_KEY=your_youtube_api_key_here" > .env
   ```

4. **Run the application**
   ```bash
   python app.py
   ```
   The models will be automatically downloaded from Hugging Face Hub on first run.

5. **Open the web interface**
   ```bash
   # Option 1: Direct file opening
   # Double-click on Project.html
   
   # Option 2: HTTP server (recommended)
   python -m http.server 8000
   # Then open: http://localhost:8000/Project.html
   ```

## Usage

### Web Interface
1. Open the web interface in your browser
2. Enter a YouTube video URL or Video ID
3. Click "Submit" to analyze comments
4. Browse through paginated results with sentiment analysis

### API Usage
```python
import requests

# Analyze sentiment
response = requests.post('http://localhost:5000/analyze_sentiment', 
                        json={'text': 'วิดีโอนี้สนุกมาก'})
result = response.json()
print(result)
# Output: {'sentiment': {'subtask1': 'positive', 'subtask2': 'compliment'}}
```

### Direct Model Usage
```python
from transformers import BertTokenizer, BertForSequenceClassification
import torch

# Load model from Hugging Face Hub
tokenizer = BertTokenizer.from_pretrained("MrPanuwit/thai-youtube-sentiment-subtask1")
model = BertForSequenceClassification.from_pretrained("MrPanuwit/thai-youtube-sentiment-subtask1")

# Predict
text = "วิดีโอนี้สนุกมาก"
inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
outputs = model(**inputs)
prediction = torch.argmax(outputs.logits, dim=-1)
```

## Project Structure

```
├── app.py                  # Flask API server
├── Project.html              # Web interface
├── Project.js                # Frontend JavaScript
├── main.css               # Styling
├── requirements.txt       # Python dependencies
├── .env                   # Environment variables (create this)
├── .gitignore            # Git ignore rules
└── README.md             # This file
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Check API status and model source |
| `/analyze_sentiment` | POST | Analyze text sentiment |
| `/model_info` | GET | Get detailed model information |

### API Examples

#### Health Check
```bash
curl http://localhost:5000/health
```

#### Sentiment Analysis
```bash
curl -X POST http://localhost:5000/analyze_sentiment \
  -H "Content-Type: application/json" \
  -d '{"text": "วิดีโอนี้น่าเบื่อมาก"}'
```

#### Model Information
```bash
curl http://localhost:5000/model_info
```

## Configuration

### Environment Variables
```bash
# .env file
YOUTUBE_API_KEY=your_youtube_api_key_here
```

### Model Configuration
The application automatically uses models from Hugging Face Hub. Models are downloaded and cached locally on first use.

## Model Performance

| Model | Task | Classes | Accuracy |
|-------|------|---------|----------|
| Subtask 1 | Sentiment Analysis | positive, negative, neutral | ~85% |
| Subtask 2 | Category Classification | complaint, compliment, general | ~80% |

## Development

### Local Development
```bash
# Run with auto-reload for development
python app.py
```

### Running Tests
```bash
# Test API endpoints
python -m pytest tests/
```

### Contributing
1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Commit changes: `git commit -am 'Add feature'`
4. Push to branch: `git push origin feature-name`
5. Submit a Pull Request

## Key Technologies

- **Backend**: Flask, PyTorch, Transformers
- **Frontend**: HTML5, JavaScript, Bootstrap
- **ML Models**: BERT (bert-base-multilingual-cased)
- **Model Hosting**: Hugging Face Hub
- **APIs**: YouTube Data API v3

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Hugging Face](https://huggingface.co) for model hosting and transformers library
- [Google](https://ai.google) for BERT architecture
- [YouTube API](https://developers.google.com/youtube) for data access
- Thai NLP community for inspiration

## Support

- **Bug Reports**: [Create an Issue](https://github.com/YOUR_USERNAME/thai-youtube-sentiment/issues)
- **Feature Requests**: [Create an Issue](https://github.com/YOUR_USERNAME/thai-youtube-sentiment/issues)
- **Star this repo** if you find it helpful!
- **Follow** for updates

## Links

- [Live Demo](https://your-demo-link.com) (if available)
- [Hugging Face Models](https://huggingface.co/MrPanuwit)
- [API Documentation](https://your-api-docs-link.com) (if available)

---

**Made with ❤️ for the Thai NLP community**

*Developed by [Your Name] - Feel free to reach out for collaborations!*