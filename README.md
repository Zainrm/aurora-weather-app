# 🌦️ Aurora Weather Application

> AI-Powered Personalized Weather Forecasting Web Platform for Event Planning — Final Year Project (6500SEPA)

![Node.js](https://img.shields.io/badge/Node.js-18+-green) ![Python](https://img.shields.io/badge/Python-3.9+-blue) ![Flask](https://img.shields.io/badge/Flask-2.x-red) ![License](https://img.shields.io/badge/License-MIT-purple)

## Overview

Aurora goes beyond displaying weather data. It uses a custom-trained Machine Learning model, a Large Language Model (LLM), Google Calendar integration, chatbot & automated email briefings to provide users with context-aware, actionable weather intelligence.

**No mainstream weather app combines all four of these:**
- ML-based commute risk classification by transport mode
- LLM-generated personalised AI recommendations
- Google Calendar event weather impact assessment
- Automated daily and weekly email briefings via n8n

## Features

| Feature | Description |
|---|---|
| Real-time weather | Current conditions via OpenWeatherMap API |
| 5-day forecast | Daily temperature range and weather icons via Open-Meteo |
| ML Commute Risk | Custom Gradient Boosting model — 97.88% test accuracy |
| AI Recommendations | HuggingFace LLM with weather + calendar context |
| Google Calendar | OAuth2 integration with per-event weather impact badges |
| AI Chatbot | Context-aware assistant backed by HuggingFace LLM |
| Email Briefings | Daily 07:00 + weekly Sunday 08:00 via n8n + Gmail SMTP |
| Supabase Storage | Chat history persisted to PostgreSQL |
| Animated Icons | Meteocons SVG icons with day/night variants |
| Dark/Light Theme | CSS variable theme system with localStorage persistence |

## ML Model Results

| Metric | Result |
|---|---|
| Test Accuracy (hold-out 20%) | **97.88%** |
| 5-Fold CV Mean Accuracy | **97.55%** |
| CV Standard Deviation | ±0.41% |
| CV–Test Gap | +0.33% (no overfitting) |
| Training Records | 8,000 synthetic records |
| Risk Classes | Low / Moderate / High |
| Transport Modes | Walking, Cycling, Driving, Public Transit |

## Tech Stack

**Frontend:** HTML5, Tailwind CSS, Vanilla JavaScript (ES6+), Meteocons SVG  
**Backend:** Node.js, Express.js, Axios  
**ML Service:** Python, Flask, scikit-learn, pandas, joblib  
**Database:** Supabase (PostgreSQL)  
**Automation:** n8n + Gmail SMTP  
**APIs:** OpenWeatherMap, Open-Meteo, HuggingFace Inference, Google Calendar v3


## Project Structure
```bash
aurora-weather-app/
├── server.js           # Node.js/Express backend — API gateway
├── package.json
├── .env.example        # Environment variable template
├── public/
│   ├── index.html      # Frontend markup
│   ├── style.css       # All styling and CSS theme system
│   └── app.js          # All frontend logic 
└── ml_model/
    ├── app.py          # Flask ML microservice — POST /predict
    ├── step1_generate_dataset.py
    ├── step2_train_model.py
    ├── step3_verify_model.py
    └── requirements.txt
```
## Getting Started

### Prerequisites
- Node.js 18+
- Python 3.9+
- A running n8n instance (optional — for email briefings)
- Supabase account (optional — for chat history)

### Installation

1. Clone the repository
```bash
git clone https://github.com/YourUsername/aurora-weather-app.git
cd aurora-weather-app
```

2. Install Node.js dependencies
```bash
npm install
```

3. Install Python dependencies
```bash
cd ml_model
pip install -r requirements.txt
cd ..
```

4. Set up environment variables
```bash
cp .env.example .env
# Edit .env and fill in your actual API keys
```

5. Train the ML model (or use a pre-trained one if provided)
```bash
cd ml_model
python step1_generate_dataset.py
python step2_train_model.py
cd ..
```

6. Start the Flask ML service (in a separate terminal)
```bash
cd ml_model
python app.py
```

7. Start the Node.js server
```bash
node server.js
```

8. Open http://localhost:3000 in your browser

## API Keys Required

| Key | Where to Get It |
|---|---|
| OPENWEATHER_APPID | https://openweathermap.org/api |
| HF_TOKEN | https://huggingface.co/settings/tokens |
| SUPABASE_URL + SUPABASE_ANON_KEY | https://supabase.com → Project Settings → API |

## Module: 6500SEPA — BSc (Hons) Software Engineering Final Year Project