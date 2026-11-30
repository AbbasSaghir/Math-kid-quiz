"""
Math Quiz App - Flask Backend
Uses a trained MNIST digit classification model to read children's handwritten answers.
"""

import os
import random
import base64
import numpy as np
from io import BytesIO
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from flask import Flask, render_template, request, jsonify, session

app = Flask(__name__)
app.secret_key = "math-quiz-secret-key-2024"

# ─── Load or build the model ────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "mnist_model.keras")

def build_and_train_model():
    """Builds and trains the MNIST model from scratch (matches the notebook)."""
    print("Training MNIST digit model...")
    (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
    X_train = X_train / 255.0
    X_test  = X_test  / 255.0

    model = keras.Sequential([
        keras.layers.Flatten(input_shape=(28, 28)),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dense(10,  activation='softmax'),
    ])
    model.compile(loss='sparse_categorical_crossentropy', optimizer='Adam', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=10, validation_split=0.2, verbose=1)
    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    return model

if os.path.exists(MODEL_PATH):
    print(f"Loading saved model from {MODEL_PATH}")
    model = keras.models.load_model(MODEL_PATH)
else:
    model = build_and_train_model()

# ─── Problem generator ───────────────────────────────────────────────────────
OPERATIONS = {
    'addition':       ('+',  lambda a, b: a + b),
    'subtraction':    ('−',  lambda a, b: a - b),
    'multiplication': ('×',  lambda a, b: a * b),
    'division':       ('÷',  lambda a, b: a // b),
}

def generate_problem():
    """Generate a math problem whose answer is a single digit (0–9)."""
    op_name = random.choice(list(OPERATIONS.keys()))
    symbol, fn = OPERATIONS[op_name]

    for _ in range(1000):
        if op_name == 'addition':
            a, b = random.randint(0, 9), random.randint(0, 9)
        elif op_name == 'subtraction':
            a, b = random.randint(1, 9), random.randint(0, 9)
            if a < b:
                a, b = b, a   # ensure non-negative
        elif op_name == 'multiplication':
            a = random.randint(1, 9)
            b = random.randint(0, 9 // a)   # keep answer ≤ 9
        else:  # division
            b = random.randint(1, 9)
            a = b * random.randint(0, 9 // b)  # exact integer, ≤ 9

        answer = fn(a, b)
        if 0 <= answer <= 9:
            return {'a': a, 'b': b, 'op': symbol, 'op_name': op_name, 'answer': int(answer)}

    return {'a': 2, 'b': 3, 'op': '+', 'op_name': 'addition', 'answer': 5}

# ─── Image preprocessing ─────────────────────────────────────────────────────
def preprocess_canvas(data_url: str) -> np.ndarray:
    """
    Convert a base64 canvas PNG to a 28×28 grayscale array
    matching MNIST format (white digit on black background).
    """
    header, encoded = data_url.split(',', 1)
    img_bytes = base64.b64decode(encoded)
    img = Image.open(BytesIO(img_bytes)).convert('L')   # grayscale

    # Invert: canvas is black-on-white; MNIST is white-on-black
    img = Image.fromarray(255 - np.array(img))

    # Crop to bounding box, scale proportionally to fit 20×20, and center on 28×28
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
        w, h = img.size
        scale = 20.0 / max(w, h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.LANCZOS)
        canvas = Image.new('L', (28, 28), 0)
        canvas.paste(img, ((28 - new_w) // 2, (28 - new_h) // 2))
        img = canvas
    else:
        img = img.resize((28, 28), Image.LANCZOS)

    arr = np.array(img) / 255.0
    return arr.reshape(1, 28, 28)

# ─── Routes ──────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/problem')
def get_problem():
    problem = generate_problem()
    session['answer'] = problem['answer']
    return jsonify({
        'question': f"{problem['a']} {problem['op']} {problem['b']} = ?",
        'op_name':  problem['op_name'],
    })

@app.route('/api/check', methods=['POST'])
def check_answer():
    data     = request.get_json()
    data_url = data.get('image')
    correct_answer = session.get('answer')

    if not data_url or correct_answer is None:
        return jsonify({'error': 'Missing data'}), 400

    try:
        arr = preprocess_canvas(data_url)
        probs      = model.predict(arr, verbose=0)
        predicted  = int(np.argmax(probs))
        confidence = float(np.max(probs)) * 100

        is_correct = (predicted == correct_answer)
        return jsonify({
            'predicted':   predicted,
            'correct':     correct_answer,
            'is_correct':  is_correct,
            'confidence':  round(confidence, 1),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    PORT = int(os.environ.get('PORT', 5050))
    DEBUG = os.environ.get('FLASK_DEBUG', '0') == '1'
    print("=" * 50)
    print(f"  Math Quiz App running at: http://localhost:{PORT}")
    print("=" * 50)
    app.run(host='127.0.0.1', port=PORT, debug=DEBUG, use_reloader=DEBUG)
