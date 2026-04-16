import time
import numpy as np
import sounddevice as sd
import tensorflow as tf
import tensorflow_hub as hub
import csv

# --- 1. Настройки ---
SAMPLE_RATE = 16000  # Частота дискретизации (строго 16 кГц для YAMNet)
DURATION = 1.0  # Окно анализа (1 секунда)
THRESHOLD = 0.3  # Порог уверенности для базовых звуков YAMNet
CUSTOM_THRESHOLD = 0.80  # Порог сходства для кастомного звука (80%)


# --- 2. Вспомогательная математика ---
def cosine_similarity(v1, v2):
    """Вычисляет косинусное сходство между двумя векторами (от -1 до 1)."""
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    return dot_product / (norm_v1 * norm_v2)


# --- 3. Загрузка модели и данных ---
print("Загрузка модели YAMNet...")
model = hub.load('https://tfhub.dev/google/yamnet/1')

# Загрузка словаря базовых классов
class_map_path = model.class_map_path().numpy().decode('utf-8')
class_names = []
with open(class_map_path) as csvfile:
    reader = csv.DictReader(csvfile)
    for row in reader:
        class_names.append(row['display_name'])

# Загрузка кастомного звука (если есть)
print("Проверка пользовательских звуков...")
try:
    custom_sound_embedding = np.load("my_custom_sound.npy")
    print("✅ Файл 'my_custom_sound.npy' найден. Кастомный звук активирован!\n")
except FileNotFoundError:
    custom_sound_embedding = None
    print("⚠️ Файл 'my_custom_sound.npy' не найден. Работаем только с базовой библиотекой звуков.\n")

print("🎧 Начинаю слушать микрофон... (Нажмите Ctrl+C для остановки)")


# --- 4. Логика обработки аудиопотока ---
def process_audio_chunk(indata, frames, time_info, status):
    if status:
        print(f"Статус микрофона: {status}")

    # Подготавливаем аудиоданные
    audio_data = indata.flatten()

    # Получаем предсказания от нейросети
    scores, embeddings, spectrogram = model(audio_data)

    # --- ЭТАП А: Проверка на кастомный звук ---
    if custom_sound_embedding is not None:
        # Усредняем эмбеддинги за последнюю секунду
        current_embedding = np.mean(embeddings.numpy(), axis=0)

        # Сравниваем с эталоном
        similarity = cosine_similarity(current_embedding, custom_sound_embedding)

        if similarity > CUSTOM_THRESHOLD:
            print(f"[{time.strftime('%H:%M:%S')}] 🎯🔥 СРАБАТЫВАНИЕ КАСТОМНОГО ЗВУКА! (Сходство: {similarity:.2f})")
            return  # Прерываем функцию, чтобы не спамить базовыми классами

    # --- ЭТАП Б: Поиск среди базовых звуков YAMNet ---
    mean_scores = np.mean(scores.numpy(), axis=0)
    top_class_index = np.argmax(mean_scores)
    top_score = mean_scores[top_class_index]

    if top_score > THRESHOLD:
        detected_sound = class_names[top_class_index]
        if detected_sound != "Silence":
            print(f"[{time.strftime('%H:%M:%S')}] 🔔 {detected_sound} (Уверенность: {top_score:.2f})")


# --- 5. Запуск микрофона ---
try:
    with sd.InputStream(samplerate=SAMPLE_RATE,
                        channels=1,
                        dtype='float32',
                        blocksize=int(SAMPLE_RATE * DURATION),
                        callback=process_audio_chunk):
        while True:
            time.sleep(0.1)

except KeyboardInterrupt:
    print("\nОстановка мониторинга.")
except Exception as e:
    print(f"\nОшибка: {e}")