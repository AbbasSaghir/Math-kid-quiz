# ✏️ Math Quiz App

A fun web app where children draw their answers to math problems on a canvas, and a trained MNIST neural network reads and judges them!

## 📁 Project Structure

```
math-quiz-app/
├── app.py               # Flask backend + model loading/inference
├── requirements.txt     # Python dependencies
├── mnist_model.keras    # Saved model (auto-generated on first run)
└── templates/
    └── index.html       # Frontend with drawing canvas
```

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install flask tensorflow numpy pillow
```

### 2. Start the server
```bash
cd math-quiz-app
python app.py
```

### 3. Open in browser
Go to: **http://localhost:5050**

> **First run:** The app will train the MNIST model from scratch (~1-2 mins). After that it saves `mnist_model.keras` and loads instantly.

## 🎮 How it Works

1. A math problem appears (e.g. `3 × 2 = ?`)
2. The child draws the answer digit on the canvas
3. Click **✅ Check!** — the model predicts what digit was drawn
4. App shows 🎉 **Correct!** or 😅 **Wrong!** with feedback
5. Click **➡ Next** for a new problem

## 🧠 The Model

- **Architecture:** Flatten → Dense(128, ReLU) → Dense(10, Softmax)
- **Dataset:** MNIST (60,000 handwritten digit images)
- **Accuracy:** ~97.6%
- **Recognizes:** Digits 0–9

## ➕ Supported Operations

| Operation      | Symbol | Example |
|----------------|--------|---------|
| Addition       | +      | 3 + 4 = 7 |
| Subtraction    | −      | 8 − 3 = 5 |
| Multiplication | ×      | 2 × 4 = 8 |
| Division       | ÷      | 6 ÷ 2 = 3 |

> All answers are kept within **0–9** so the single-digit model works perfectly.

## 💡 Tips for Best Accuracy

- Draw the digit **large and centered** in the box
- Use a **thick, clear stroke**
- Write naturally — the model was trained on human handwriting
