"""
Скрипт для обучения модели классификации одежды
Использует Fashion-MNIST датасет с расширенными классами
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import os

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

def load_and_prepare_data():
    """Загрузка и подготовка данных Fashion-MNIST"""
    print("Загрузка Fashion-MNIST датасета...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    
    # Нормализация пикселей в диапазон [0, 1]
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Добавление размерности для каналов (28x28x1)
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)
    
    # Конвертация меток в категориальный формат
    y_train = keras.utils.to_categorical(y_train, 10)
    y_test = keras.utils.to_categorical(y_test, 10)
    
    print(f"Обучающая выборка: {x_train.shape}")
    print(f"Тестовая выборка: {x_test.shape}")
    
    return (x_train, y_train), (x_test, y_test)

def create_model():
    """Создание улучшенной модели CNN для классификации одежды"""
    model = keras.Sequential([
        # Первый блок свертки
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Второй блок свертки
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Третий блок свертки
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.25),
        
        # Полносвязные слои
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_model():
    """Обучение модели"""
    # Загрузка данных
    (x_train, y_train), (x_test, y_test) = load_and_prepare_data()
    
    # Создание модели
    model = create_model()
    model.summary()
    
    # Callbacks
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            'model/clothing_classifier.h5',
            save_best_only=True,
            monitor='val_accuracy',
            mode='max'
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True
        )
    ]
    
    # Обучение
    print("\nНачало обучения...")
    print("Проверка классов Fashion-MNIST:")
    print("0: T-shirt/top -> Футболка/Топ")
    print("1: Trouser -> Брюки")
    print("2: Pullover -> Свитер/Кофта")
    print("3: Dress -> Платье")
    print("4: Coat -> Пальто")
    print("5: Sandal -> Сандали")
    print("6: Shirt -> Рубашка")
    print("7: Sneaker -> Кроссовки")
    print("8: Bag -> Сумка")
    print("9: Ankle boot -> Ботинки")
    print()
    
    history = model.fit(
        x_train, y_train,
        batch_size=128,
        epochs=30,  # Увеличено количество эпох
        validation_data=(x_test, y_test),
        callbacks=callbacks,
        verbose=1
    )
    
    # Проверка точности по классам
    print("\nПроверка точности по каждому классу:")
    y_pred = model.predict(x_test, verbose=0)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    
    for i, class_name in enumerate(CLASS_NAMES):
        class_mask = y_true_classes == i
        if np.sum(class_mask) > 0:
            class_accuracy = np.mean(y_pred_classes[class_mask] == i)
            print(f"{class_name}: {class_accuracy*100:.2f}%")
    
    # Оценка модели
    print("\nОценка модели на тестовой выборке...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Точность на тестовой выборке: {test_accuracy:.4f}")
    
    # Сохранение модели
    model.save('model/clothing_classifier.h5')
    print("\nМодель сохранена в model/clothing_classifier.h5")
    
    return model

if __name__ == '__main__':
    # Создание директории для модели
    os.makedirs('model', exist_ok=True)
    
    # Обучение
    model = train_model()

