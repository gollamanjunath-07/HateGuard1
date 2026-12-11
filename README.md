
# 🛡️ HateGuard – AI-Based Hate Speech Detection System

HateGuard is a Machine Learning-based web application that detects and classifies harmful text into three categories: **Hate Speech, Offensive Language, and Neither (Safe)**.

It helps identify harmful online content and supports moderators in reviewing flagged comments through an admin dashboard.

## 🌐 Live Demo

🚀 **Try HateGuard:** https://hateguard1-1.onrender.com

## 🚀 Features

- User Registration and Login
- Machine Learning-based Text Detection
- Three-category Text Classification
- Confidence Score for Predictions
- Detection History
- Content Moderation
- Role-Based Access Control
- Admin Dashboard with Analytics
- SQLite Database Integration

## 🧠 Classification Categories

| Class | Category | Description |
|---|---|---|
| 0 | Hate Speech | Content targeting people based on identity |
| 1 | Offensive Language | Insulting or abusive language |
| 2 | Neither (Safe) | Normal, non-harmful text |

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Flask | Backend web framework |
| Scikit-learn | Machine Learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Classification algorithm |
| Pandas & NumPy | Data preprocessing |
| SQLite | Database management |
| HTML & CSS | Frontend design |
| JavaScript | Interactive functionality |
| Chart.js | Dashboard analytics |
| Joblib | Model saving and loading |

## 📂 Project Structure

```text
HateGuard/
│
├── app.py
├── db.py
├── init_db.py
├── train_model.py
├── inspect_data.py
├── test_model.py
├── requirements.txt
├── Procfile
│
├── data/
│   └── labeled_data.csv
│
├── model/
│   └── hate_model.pkl
│
├── instance/
│   └── hateguard.db
│
├── templates/
│   ├── base.html
│   ├── login.html
│   ├── register.html
│   ├── dashboard.html
│   ├── detect.html
│   ├── history.html
│   ├── moderation.html
│   └── 403.html
│
└── static/
    ├── css/
    │   └── style.css
    └── js/
        └── dashboard.js
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/gollamanjunath-07/HateGuard.git
cd HateGuard
```

### 2. Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Secret Key

```bash
export HATEGUARD_SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
```

### 5. Initialize Database

```bash
python init_db.py
```

### 6. Run Application

```bash
python app.py
```

Open in your browser:

http://127.0.0.1:5000

## 🔍 How It Works

1. User enters text into the application.
2. Text is processed by the trained ML model.
3. TF-IDF converts text into numerical features.
4. Logistic Regression predicts the category.
5. The application displays the prediction and confidence score.
6. Detection results are stored in the SQLite database.
7. Moderators can review flagged content.

## 🎯 Project Objectives

- Automatically detect harmful online text.
- Classify text using Machine Learning.
- Identify hate speech and offensive language.
- Maintain detection history.
- Support content moderation.
- Provide analytics through an admin dashboard.

## 🔮 Future Enhancements

- Improve model performance using larger datasets.
- Support multiple languages.
- Detect harmful content in images.
- Develop real-time social media moderation.
- Enhance prediction performance.

## 👨‍💻 Developer

**Golla Manjunath**

B.Tech – Computer Science and Engineering (Data Science)

Rajeev Gandhi Memorial College of Engineering and Technology (RGMCET)

- GitHub: https://github.com/gollamanjunath-07
- Live Project: https://hateguard1-1.onrender.com

## 📜 License

This project is developed for academic and educational purposes.
