"""
Лабораторная работа №3: Генерация текста с помощью LSTM
Используется TensorFlow/Keras
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import random
import os

# Отключение oneDNN предупреждений
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Настройка для воспроизводимости результатов
np.random.seed(42)
tf.random.set_seed(42)

print(f"TensorFlow версия: {tf.__version__}")


def load_and_preprocess_text(file_path):
    """
    Загрузка и предобработка текстового файла
    """
    print(f"\nЗагрузка текста из {file_path}...")

    with open(file_path, 'r', encoding='utf-8') as file:
        text = file.read()

    print(f"Размер текста: {len(text)} символов")
    print(f"Первые 200 символов:\n{text[:200]}")

    return text


def create_char_mappings(text):
    """
    Создание отображений символ -> индекс и индекс -> символ
    """
    chars = sorted(list(set(text)))
    print(f"\nВсего уникальных символов: {len(chars)}")

    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    idx_to_char = {i: ch for i, ch in enumerate(chars)}

    return chars, char_to_idx, idx_to_char


def create_sequences(text, char_to_idx, seq_length=100):
    """
    Создание последовательностей для обучения
    """
    print(f"\nСоздание последовательностей (длина: {seq_length})...")

    sequences = []
    next_chars = []

    for i in range(0, len(text) - seq_length, 1):
        seq = text[i:i + seq_length]
        next_char = text[i + seq_length]
        sequences.append(seq)
        next_chars.append(next_char)

    print(f"Всего последовательностей: {len(sequences)}")

    # Векторизация
    X = np.zeros((len(sequences), seq_length, len(char_to_idx)), dtype=np.bool_)
    y = np.zeros((len(sequences), len(char_to_idx)), dtype=np.bool_)

    for i, seq in enumerate(sequences):
        for t, char in enumerate(seq):
            X[i, t, char_to_idx[char]] = 1
        y[i, char_to_idx[next_chars[i]]] = 1

    print(f"X форма: {X.shape}")
    print(f"y форма: {y.shape}")

    return X, y, sequences


def create_lstm_model(vocab_size, seq_length, lstm_units=128, dropout_rate=0.2):
    """
    Создание LSTM модели
    """
    print(f"\nСоздание LSTM модели...")
    print(f"Размер словаря: {vocab_size}")
    print(f"Длина последовательности: {seq_length}")
    print(f"LSTM нейронов: {lstm_units}")

    model = Sequential([
        LSTM(lstm_units, input_shape=(seq_length, vocab_size), return_sequences=False),
        Dropout(dropout_rate),
        Dense(vocab_size, activation='softmax')
    ])

    model.compile(
        loss='categorical_crossentropy',
        optimizer=Adam(learning_rate=0.01),
        metrics=['accuracy']
    )

    model.summary()

    return model


def sample_with_temperature(preds, temperature=1.0):
    """
    Сэмплирование следующего символа с температурой
    """
    preds = np.asarray(preds).astype('float64')
    preds = np.log(preds + 1e-7) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)


def generate_text(model, idx_to_char, char_to_idx, seed_text, length=500, temperature=1.0):
    """
    Генерация нового текста
    """
    print(f"\nГенерация текста (длина: {length}, температура: {temperature})...")
    print(f"Начальный текст: \"{seed_text[:50]}...\"")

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
        next_index = sample_with_temperature(preds, temperature)
        next_char = idx_to_char[next_index]

        generated += next_char

    return generated


def train_model(model, X, y, epochs=50, batch_size=128):
    """
    Обучение модели
    """
    print(f"\nНачало обучения...")
    print(f"Эпох: {epochs}")
    print(f"Размер батча: {batch_size}")

    os.makedirs('models', exist_ok=True)

    checkpoint = ModelCheckpoint(
        'models/lstm_text_gen_best.h5',
        monitor='loss',
        save_best_only=True,
        verbose=1
    )

    early_stop = EarlyStopping(
        monitor='loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )

    history = model.fit(
        X, y,
        batch_size=batch_size,
        epochs=epochs,
        callbacks=[checkpoint, early_stop],
        verbose=1
    )

    return history


def plot_results(history):
    """
    Визуализация процесса обучения
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # График потерь
    axes[0].plot(history.history['loss'], 'b-')
    axes[0].set_title('Функция потерь (Loss)')
    axes[0].set_xlabel('Эпоха')
    axes[0].set_ylabel('Loss')
    axes[0].grid(True, alpha=0.3)

    # График точности
    axes[1].plot(history.history['accuracy'], 'r-')
    axes[1].set_title('Точность (Accuracy)')
    axes[1].set_xlabel('Эпоха')
    axes[1].set_ylabel('Accuracy')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/training_history.png', dpi=150, bbox_inches='tight')
    plt.show()


def save_results(generated_texts, temperatures):
    """
    Сохранение сгенерированных текстов
    """
    os.makedirs('results', exist_ok=True)

    with open('results/generated_texts.txt', 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("РЕЗУЛЬТАТЫ ГЕНЕРАЦИИ ТЕКСТА LSTM\n")
        f.write("="*60 + "\n\n")

        for temp, text in generated_texts:
            f.write(f"\n{'='*60}\n")
            f.write(f"ТЕМПЕРАТУРА: {temp}\n")
            f.write(f"{'='*60}\n\n")
            f.write(text)
            f.write("\n\n")

    print("\nРезультаты сохранены в results/generated_texts.txt")


def main():
    """
    Основная функция
    """
    print("="*60)
    print("ЛАБОРАТОРНАЯ РАБОТА №3")
    print("ГЕНЕРАЦИЯ ТЕКСТА С ПОМОЩЬЮ LSTM")
    print("="*60)

    # Параметры
    SEQ_LENGTH = 100
    LSTM_UNITS = 128
    DROPOUT_RATE = 0.2
    EPOCHS = 30  # Уменьшил для быстрого обучения
    BATCH_SIZE = 128

    # 1. Загрузка текста
    text = load_and_preprocess_text('data/input_text.txt')

    # 2. Создание отображений
    chars, char_to_idx, idx_to_char = create_char_mappings(text)
    vocab_size = len(chars)

    # 3. Создание последовательностей
    X, y, sequences = create_sequences(text, char_to_idx, SEQ_LENGTH)

    # 4. Создание модели
    model = create_lstm_model(vocab_size, SEQ_LENGTH, LSTM_UNITS, DROPOUT_RATE)

    # 5. Обучение
    history = train_model(model, X, y, EPOCHS, BATCH_SIZE)

    # 6. Визуализация
    plot_results(history)

    # 7. Генерация текста
    seed_text = text[:SEQ_LENGTH]
    generated_texts = []
    temperatures = [0.3, 0.6, 1.0, 1.2]

    print("\n" + "="*60)
    print("ГЕНЕРАЦИЯ ТЕКСТА С РАЗНЫМИ ТЕМПЕРАТУРАМИ")
    print("="*60)

    for temp in temperatures:
        print(f"\n--- Температура: {temp} ---")
        generated = generate_text(
            model, idx_to_char, char_to_idx,
            seed_text=seed_text[:50],
            length=300,
            temperature=temp
        )
        generated_texts.append((temp, generated))

        print(f"\nРезультат ({temp}):")
        print("-"*40)
        print(generated[:500])
        print("-"*40)

    # 8. Сохранение результатов
    save_results(generated_texts)

    # 9. Сохранение модели
    model.save('models/lstm_text_gen_final.h5')
    print("\nФинальная модель сохранена в models/lstm_text_gen_final.h5")

    print("\n" + "="*60)
    print("РАБОТА ЗАВЕРШЕНА!")
    print("="*60)


if __name__ == "__main__":
    main()