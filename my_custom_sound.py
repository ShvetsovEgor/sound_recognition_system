import numpy as np
import sounddevice as sd
import tensorflow_hub as hub
import time

SAMPLE_RATE = 16000
DURATION = 2.0

print("Загрузка YAMNet...")
model = hub.load('https://tfhub.dev/google/yamnet/1')


def record_and_get_embedding():
    print(f"\n🎤 Приготовьтесь издать звук... Запись начнется через:")
    for i in range(3, 0, -1):
        print(i)
        time.sleep(1)

    print("🔴 ЗАПИСЬ ИДЕТ! Издавайте звук!")
    audio_data = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
    sd.wait()
    print("✅ Запись завершена.")

    audio_data = audio_data.flatten()

    _, embeddings, _ = model(audio_data)

    mean_embedding = np.mean(embeddings.numpy(), axis=0)

    return mean_embedding



my_embedding = record_and_get_embedding()


np.save("my_custom_sound.npy", my_embedding)
print("\n💾 Эмбеддинг успешно сохранен в файл 'my_custom_sound.npy'!")