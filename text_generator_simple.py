"""
Упрощенная версия генератора текста LSTM
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

def load_text(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

def prepare_data(text, seq_length=100):
    chars = sorted(list(set(text)))
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    idx_to_char = {i: ch for i, ch in enumerate(chars)}
    vocab_size = len(chars)

    X = []
    y = []
    for i in range(0, len(text) - seq_length, 1):
        X.append([char_to_idx[ch] for ch in text[i:i+seq_length]])
        y.append(char_to_idx[text[i+seq_length]])

    X = np.array(X)
    y = np.array(y)

    X_one_hot = np.zeros((X.shape[0], seq_length, vocab_size), dtype=np.float32)
    for i, seq in enumerate(X):
        for t, idx in enumerate(seq):
            X_one_hot[i, t, idx] = 1

    y_one_hot = tf.keras.utils.to_categorical(y, num_classes=vocab_size)

    return X_one_hot, y_one_hot, char_to_idx, idx_to_char, vocab_size

def create_model(vocab_size, seq_length):
    model = Sequential([
        LSTM(64, input_shape=(seq_length, vocab_size)),
        Dropout(0.2),
        Dense(vocab_size, activation='softmax')
    ])
    model.compile(loss='categorical_crossentropy', optimizer=Adam(0.01), metrics=['accuracy'])
    model.summary()
    return model

def generate_text(model, idx_to_char, char_to_idx, seed_text, length=300, temperature=1.0):
    generated = seed_text
    seq_length = model.input_shape[1]

    for _ in range(length):
        if len(generated) < seq_length:
            padded = generated
        else:
            padded = generated[-seq_length:]

        x = np.zeros((1, seq_length, len(char_to_idx)))
        for t, char in enumerate(padded):
            if char in char_to_idx:
                x[0, t, char_to_idx[char]] = 1

        preds = model.predict(x, verbose=0)[0]
        preds = np.log(preds + 1e-7) / temperature
        preds = np.exp(preds) / np.sum(np.exp(preds))
        next_idx = np.random.choice(range(len(preds)), p=preds)
        generated += idx_to_char[next_idx]

    return generated

# Создание папок
os.makedirs('data', exist_ok=True)
os.makedirs('results', exist_ok=True)
os.makedirs('models', exist_ok=True)

print("Загрузка текста...")
text = load_text('data/input_text.txt')
print(f"Размер текста: {len(text)} символов")

print("Подготовка данных...")
X, y, char_to_idx, idx_to_char, vocab_size = prepare_data(text, seq_length=100)
print(f"X форма: {X.shape}")

print("Создание модели...")
model = create_model(vocab_size, 100)

print("Обучение...")
model.fit(X, y, batch_size=64, epochs=20, validation_split=0.1, verbose=1)

print("Генерация текста...")
seed = text[:100]

with open('results/final_generation.txt', 'w', encoding='utf-8') as f:
    f.write("ГЕНЕРИРОВАННЫЙ ТЕКСТ LSTM\n")
    f.write("="*60 + "\n\n")

    for temp in [0.5, 1.0, 1.5]:
        print(f"\n--- Температура {temp} ---")
        generated = generate_text(model, idx_to_char, char_to_idx, seed, length=500, temperature=temp)

        f.write(f"\n=== ТЕМПЕРАТУРА: {temp} ===\n")
        f.write(generated)
        f.write("\n\n")

        print(generated[:300])
        print("...")

model.save('models/lstm_simple.h5')
print("\nГотово! Результат в results/final_generation.txt")