"""
Flask приложение для классификации одежды по изображению
"""
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import io
import os

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Классы одежды
CLASS_NAMES = [
    'Футболка/Топ',
    'Брюки',
    'Свитер/Кофта',
    'Платье',
    'Пальто',
    'Сандали',
    'Рубашка',
    'Кроссовки',
    'Сумка',
    'Ботинки'
]

# Загрузка модели
model = None
def load_model():
    global model
    if model is None:
        try:
            model = keras.models.load_model('model/clothing_classifier.h5')
            print("Модель успешно загружена")
        except Exception as e:
            print(f"Ошибка загрузки модели: {e}")
            print("Убедитесь, что модель обучена. Запустите train_model.py")
    return model

def preprocess_image(image):
    """Предобработка изображения для модели с улучшенной обработкой"""
    # Конвертация в RGB если нужно
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Конвертация в grayscale ПЕРЕД изменением размера (лучше для качества)
    image = image.convert('L')
    
    # Улучшенное изменение размера с сохранением пропорций
    # Сначала находим центр и обрезаем до квадрата
    width, height = image.size
    size = min(width, height)
    left = (width - size) // 2
    top = (height - size) // 2
    right = left + size
    bottom = top + size
    image = image.crop((left, top, right, bottom))
    
    # Изменение размера до 28x28 с использованием LANCZOS (лучшее качество)
    image = image.resize((28, 28), Image.LANCZOS)
    
    # Конвертация в numpy array
    img_array = np.array(image, dtype=np.float32)
    
    # Улучшенная нормализация с инверсией (Fashion-MNIST использует белый фон, черные объекты)
    # Если изображение светлое, инвертируем его
    mean_brightness = np.mean(img_array)
    if mean_brightness > 127:  # Светлое изображение - инвертируем
        img_array = 255 - img_array
    
    # Нормализация в диапазон [0, 1]
    img_array = img_array / 255.0
    
    # Улучшение контраста
    img_array = np.clip((img_array - 0.5) * 1.2 + 0.5, 0.0, 1.0)
    
    # Добавление размерностей для модели (1, 28, 28, 1)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = np.expand_dims(img_array, axis=-1)
    
    return img_array

@app.route('/')
def index():
    """Главная страница"""
    return render_template('index.html', classes=CLASS_NAMES)

@app.route('/predict', methods=['POST'])
def predict():
    """Обработка запроса на классификацию"""
    if 'file' not in request.files:
        return jsonify({'error': 'Файл не найден'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'Файл не выбран'}), 400
    
    try:
        # Загрузка модели
        model = load_model()
        if model is None:
            return jsonify({'error': 'Модель не загружена. Обучите модель сначала.'}), 500
        
        # Чтение изображения
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Предобработка
        processed_image = preprocess_image(image)
        
        # Предсказание
        predictions = model.predict(processed_image, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        
        # Проверка уверенности модели
        # Если уверенность низкая, добавляем предупреждение
        all_confidences = [float(predictions[0][i]) for i in range(len(CLASS_NAMES))]
        max_confidence = max(all_confidences)
        second_max = sorted(all_confidences, reverse=True)[1] if len(all_confidences) > 1 else 0
        
        # Формирование результатов
        results = {
            'predicted_class': CLASS_NAMES[predicted_class_idx],
            'confidence': round(confidence * 100, 2),
            'all_predictions': [
                {
                    'class': CLASS_NAMES[i],
                    'confidence': round(float(predictions[0][i]) * 100, 2)
                }
                for i in range(len(CLASS_NAMES))
            ],
            'warning': None
        }
        
        # Предупреждение если уверенность низкая
        if max_confidence < 0.5:
            results['warning'] = 'Низкая уверенность модели. Попробуйте загрузить более четкое изображение.'
        elif max_confidence - second_max < 0.2:
            results['warning'] = 'Модель не уверена. Возможно, изображение нечеткое или содержит несколько предметов.'
        
        # Сортировка всех предсказаний по уверенности
        results['all_predictions'].sort(key=lambda x: x['confidence'], reverse=True)
        
        # Добавляем отладочную информацию
        print(f"Предсказание: {CLASS_NAMES[predicted_class_idx]} ({confidence*100:.2f}%)")
        print("Топ-3 предсказания:")
        for i, pred in enumerate(results['all_predictions'][:3], 1):
            print(f"  {i}. {pred['class']}: {pred['confidence']}%")
        
        return jsonify(results)
    
    except Exception as e:
        return jsonify({'error': f'Ошибка обработки: {str(e)}'}), 500

if __name__ == '__main__':
    # Создание необходимых директорий
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs('model', exist_ok=True)
    
    # Загрузка модели при старте
    load_model()
    
    print("Запуск Flask приложения...")
    print("Откройте http://localhost:5000 в браузере")
    app.run(debug=True, host='0.0.0.0', port=5000)

