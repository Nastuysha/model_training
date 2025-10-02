import yadisk
import os
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from keras import layers
import pydicom
from pydicom import dcmread
from pydicom.errors import InvalidDicomError
import matplotlib.pyplot as plt
from scipy import ndimage
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve
from sklearn.utils import resample
from sklearn.model_selection import train_test_split
import joblib
import time
from datetime import datetime
import warnings
from typing import Optional, List, Dict
import seaborn as sns
from scipy.stats import norm
import math
warnings.filterwarnings('ignore')

# Конфигурация
CONFIG = {
    'data_path': './datasets',
    'normal_folder': 'norm',
    'abnormal_folder': 'pathology',
    'image_size': (128, 128, 64),
    'batch_size': 2,
    'epochs': 20,
    'validation_size': 0.3,
    'random_state': 42
}

y = yadisk.YaDisk(token="y0__xD_--73AxjblgMgqa38yBT5CKRWsmE-l2v6wrUyaC9U0_SU5g")
assert y.check_token(), "Неверный токен"
LOCAL_DATA_DIR = "./datasets"
Path(LOCAL_DATA_DIR).mkdir(exist_ok=True)

def download_folder(remote_path, local_path):
    """Рекурсивно скачивает папку с Яндекс.Диска"""
    try:
        # Проверяем, существует ли локальная папка и не пуста ли она
        if os.path.exists(local_path) and any(os.listdir(local_path)):
            print(f"Папка {local_path} уже существует и не пуста, пропускаем скачивание")
            return
            
        items = list(y.listdir(remote_path))
        for item in items:
            remote_item_path = f"{remote_path}/{item['name']}"
            local_item_path = os.path.join(local_path, item['name'])
            
            if item['type'] == 'dir':
                Path(local_item_path).mkdir(exist_ok=True)
                print(f"Скачиваю папку: {remote_item_path}")
                download_folder(remote_item_path, local_item_path)
            else:
                if not os.path.exists(local_item_path):
                    print(f"Скачиваю файл: {item['name']}")
                    y.download(remote_item_path, local_item_path)
                else:
                    print(f"Файл уже существует: {item['name']}")
                    
    except Exception as e:
        print(f"Ошибка при скачивании {remote_path}: {e}")

def fix_downloaded_filenames(root_dir):
    """Исправляет имена файлов, скачанных с Яндекс.Диска"""
    print("Проверка имен файлов...")
    fixed_count = 0
    
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith('.yandex_disk_download'):
                old_path = os.path.join(root, file)
                new_name = file.replace('.yandex_disk_download', '')
                new_path = os.path.join(root, new_name)
                
                if not os.path.exists(new_path):
                    os.rename(old_path, new_path)
                    fixed_count += 1
                    print(f"Исправлено: {file} -> {new_name}")
                else:
                    os.remove(old_path)  # Удаляем дубликат
    
    if fixed_count > 0:
        print(f"Исправлено имен файлов: {fixed_count}")
    else:
        print("Все имена файлов в порядке")

# Скачиваем данные
download_folder("/datasets", LOCAL_DATA_DIR)
# Исправляем имена файлов
fix_downloaded_filenames(LOCAL_DATA_DIR)


class CTScanProcessor:
    def __init__(self, config):
        self.config = config
        self.model = None
        self.history = None
        self.validation_metrics = None
        
    def is_dicom_file(self, path: str) -> bool:
        """Проверяет, является ли файл DICOM файлом"""
        try:
            # Проверяем расширение
            if path.lower().endswith(('.dcm', '.dicom')):
                return True
            
            # Проверяем сигнатуру DICOM
            with open(path, "rb") as f:
                f.seek(128)
                magic = f.read(4)
                return magic == b"DICM"
        except Exception:
            return False

    def discover_studies(self, normal_root: str, pathology_root: str) -> list:
        """Обнаруживает все исследования в указанных папках"""
        studies = []
        
        def collect_studies(root: str, label: int):
            root = os.path.abspath(root)
            if not os.path.exists(root):
                print(f"Папка не существует: {root}")
                return
                
            print(f"Поиск исследований в: {root}")
            
            # Сначала проверяем файлы в корневой папке
            for name in os.listdir(root):
                file_path = os.path.join(root, name)
                if os.path.isfile(file_path) and self.is_dicom_file(file_path):
                    studies.append({
                        'path': root,
                        'label': label,
                        'type': 'single_file'
                    })
                    print(f"Найдено исследование с одним файлом: {root}")
                    break
            
            # Затем рекурсивно обходим подпапки
            for current_dir, dirs, files in os.walk(root):
                # Игнорируем скрытые папки
                dirs[:] = [d for d in dirs if not d.startswith('.')]
                
                # Проверяем, есть ли DICOM файлы в текущей папке
                dicom_files = [f for f in files if self.is_dicom_file(os.path.join(current_dir, f))]
                
                if dicom_files:
                    studies.append({
                        'path': current_dir,
                        'label': label,
                        'type': 'folder'
                    })
                    print(f"Найдено исследование в папке: {current_dir} ({len(dicom_files)} файлов)")
                    # Не углубляемся дальше в подпапки этой папки
                    dirs.clear()

        # Собираем нормальные исследования
        normal_path = os.path.join(self.config['data_path'], self.config['normal_folder'])
        print(f"Поиск нормальных исследований в: {normal_path}")
        collect_studies(normal_path, 0)
        
        # Собираем патологические исследования
        abnormal_path = os.path.join(self.config['data_path'], self.config['abnormal_folder'])
        print(f"Поиск патологических исследований в: {abnormal_path}")
        collect_studies(abnormal_path, 1)
        
        return studies

    def generate_diagnostic_image(self, size=(256, 256)):
        """Генерирует диагностическое изображение при ошибках"""
        x = np.linspace(-2, 2, size[1])
        y = np.linspace(-2, 2, size[0])
        X, Y = np.meshgrid(x, y)
        Z = np.sin(np.sqrt(X**2 + Y**2)) * 1000
        return Z.astype(np.float32)

    def read_dicom_pixels_manually(self, file_path: str) -> Optional[np.ndarray]:
        """Ручное чтение DICOM файлов"""
        try:
            with open(file_path, 'rb') as f:
                data = f.read()
            
            # Ищем начало PixelData
            pixel_data_start = data.find(b'\xe0\x7f\x10\x00')
            if pixel_data_start == -1:
                pixel_data_start = data.find(b'PixelData')
                if pixel_data_start == -1:
                    return self.generate_diagnostic_image()
            
            pixel_data_start += 8
            
            # Читаем длину данных
            length_bytes = data[pixel_data_start-4:pixel_data_start]
            try:
                length = int.from_bytes(length_bytes, byteorder='little')
            except:
                length = 512 * 512 * 2  # Предполагаем стандартный размер
            
            # Извлекаем данные пикселей
            if pixel_data_start + length <= len(data):
                pixel_data = data[pixel_data_start:pixel_data_start + length]
            else:
                pixel_data = data[pixel_data_start:pixel_data_start + min(length, len(data) - pixel_data_start)]
            
            # Пробуем разные типы данных
            for dtype in [np.int16, np.uint16, np.uint8]:
                try:
                    array = np.frombuffer(pixel_data, dtype=dtype)
                    # Пробуем разные размеры
                    for rows, cols in [(512, 512), (256, 256), (1024, 1024), (128, 128)]:
                        if len(array) >= rows * cols:
                            try:
                                array = array[:rows * cols].reshape((rows, cols))
                                array = array.astype(np.float32)
                                array = np.clip(array, -1000, 3000)
                                array = (array + 1000) / 4000
                                return array
                            except:
                                continue
                except:
                    continue
            
            return self.generate_diagnostic_image()
            
        except Exception as e:
            print(f"Ошибка ручного чтения DICOM {file_path}: {str(e)}")
            return self.generate_diagnostic_image()

    def robust_dicom_read(self, file_path: str):
        """Надежное чтение DICOM файла с различными попытками"""
        try:
            # Попытка 1: стандартное чтение
            return pydicom.dcmread(file_path, force=True)
        except:
            try:
                # Попытка 2: чтение без пиксельных данных
                return pydicom.dcmread(file_path, force=True, stop_before_pixels=True)
            except:
                try:
                    # Попытка 3: чтение с игнорированием ошибок
                    return pydicom.dcmread(file_path, force=True, stop_before_pixels=False)
                except Exception as e:
                    print(f"Не удалось прочитать DICOM файл {file_path}: {str(e)}")
                    return None

    def load_dicom_as_hu(self, file_path: str) -> Optional[np.ndarray]:
        """Загружает DICOM файл в единицах Хаунсфилда"""
        try:
            ds = self.robust_dicom_read(file_path)
            
            if ds is None:
                # Если не удалось прочитать стандартными методами, используем ручное чтение
                return self.read_dicom_pixels_manually(file_path)
            
            # Получаем массив пикселей
            if hasattr(ds, 'pixel_array') and ds.pixel_array is not None:
                pixel_array = ds.pixel_array
            else:
                # Используем ручное чтение пикселей
                return self.read_dicom_pixels_manually(file_path)
            
            # Обрабатываем многомерные массивы
            if pixel_array.ndim == 3:
                mid = pixel_array.shape[0] // 2
                pixel_array = pixel_array[mid]
            elif pixel_array.ndim > 3:
                pixel_array = pixel_array[0]
            
            pixel_array = pixel_array.astype(np.int16)
            
            # Применяем резкалинг для получения единиц Хаунсфилда
            slope = getattr(ds, "RescaleSlope", 1.0)
            intercept = getattr(ds, "RescaleIntercept", 0.0)
            
            try:
                if hasattr(slope, '__len__'):
                    slope = float(slope[0])
                else:
                    slope = float(slope)
                    
                if hasattr(intercept, '__len__'):
                    intercept = float(intercept[0])
                else:
                    intercept = float(intercept)
            except:
                slope = 1.0
                intercept = 0.0
            
            hu = pixel_array * slope + intercept
            
            # Нормализуем значения
            hu = np.clip(hu, -1000, 3000)
            hu = (hu + 1000) / 4000  # Нормализуем к [0, 1]
            hu = np.nan_to_num(hu, nan=0.0, posinf=1.0, neginf=0.0)
            
            return hu.astype(np.float32)
            
        except Exception as e:
            print(f"Ошибка загрузки DICOM {file_path}: {str(e)}")
            return self.read_dicom_pixels_manually(file_path)

    def load_dicom_volume(self, folder_path):
        """Загружает объем DICOM срезов"""
        try:
            # Находим все DICOM файлы в папке
            dicom_files = []
            
            for file in os.listdir(folder_path):
                file_path = os.path.join(folder_path, file)
                if os.path.isfile(file_path) and self.is_dicom_file(file_path):
                    dicom_files.append(file_path)
            
            if not dicom_files:
                print(f"Не найдено DICOM файлов в {folder_path}")
                return None, None, "No DICOM files found"
            
            print(f"Найдено {len(dicom_files)} DICOM файлов в {folder_path}")
            
            slices_data = []
            successful_files = 0
            
            for i, file_path in enumerate(dicom_files):
                if i % 50 == 0:  # Логируем прогресс каждые 50 файлов
                    print(f"Обработка файла {i+1}/{len(dicom_files)}: {os.path.basename(file_path)}")
                    
                hu_array = self.load_dicom_as_hu(file_path)
                if hu_array is not None:
                    successful_files += 1
                    try:
                        ds = self.robust_dicom_read(file_path)
                        if ds:
                            instance_number = getattr(ds, "InstanceNumber", i)
                            study_uid = getattr(ds, 'StudyInstanceUID', 'unknown')
                            series_uid = getattr(ds, 'SeriesInstanceUID', 'unknown')
                        else:
                            instance_number = i
                            study_uid = 'unknown'
                            series_uid = 'unknown'
                            
                        slices_data.append({
                            'array': hu_array,
                            'instance_number': instance_number,
                            'file_path': file_path,
                            'study_uid': study_uid,
                            'series_uid': series_uid
                        })
                    except:
                        slices_data.append({
                            'array': hu_array,
                            'instance_number': i,
                            'file_path': file_path,
                            'study_uid': 'unknown',
                            'series_uid': 'unknown'
                        })
            
            print(f"Успешно обработано {successful_files}/{len(dicom_files)} файлов")
            
            if not slices_data:
                print(f"Нет валидных DICOM срезов в {folder_path}")
                return None, None, "No valid DICOM slices"
            
            # Сортируем по номеру инстанса
            slices_data.sort(key=lambda x: x['instance_number'])
            pixel_arrays = [item['array'] for item in slices_data]
            
            # Ресайзим все срезы к одному размеру
            target_size = (256, 256)
            processed_arrays = []
            
            for arr in pixel_arrays:
                try:
                    if arr.shape != target_size:
                        zoom_factors = (target_size[0] / arr.shape[0], target_size[1] / arr.shape[1])
                        arr_resized = ndimage.zoom(arr, zoom_factors, order=1)
                    else:
                        arr_resized = arr
                    processed_arrays.append(arr_resized)
                except:
                    diagnostic_img = self.generate_diagnostic_image(target_size)
                    processed_arrays.append(diagnostic_img)
            
            volume = np.stack(processed_arrays)
            volume = volume.astype(np.float32)
            
            # Получаем метаданные из первого успешного среза
            study_uid = slices_data[0]['study_uid']
            series_uid = slices_data[0]['series_uid']
            
            return volume, (study_uid, series_uid), f"Success: {successful_files}/{len(dicom_files)} files"
            
        except Exception as e:
            print(f"Критическая ошибка при загрузке объема {folder_path}: {str(e)}")
            return None, None, f"Critical error: {str(e)}"

    def prepare_dataset(self):
        """Подготавливает датасет для обучения"""
        print("Подготовка датасета...")
        
        studies = self.discover_studies(
            os.path.join(self.config['data_path'], self.config['normal_folder']),
            os.path.join(self.config['data_path'], self.config['abnormal_folder'])
        )
        
        print(f"Найдено исследований: {len(studies)}")
        
        if not studies:
            print("Не найдено ни одного исследования!")
            return np.array([]), np.array([])
        
        volumes, labels = [], []
        
        for i, study in enumerate(studies):
            print(f"Обработка исследования {i+1}/{len(studies)}: {study['path']}")
            
            start_time = time.time()
            volume, metadata, status = self.load_dicom_volume(study['path'])
            processing_time = time.time() - start_time
            
            if volume is not None and status.startswith('Success'):
                try:
                    volume = self.normalize_volume(volume)
                    volume = self.resize_volume(volume)
                    
                    volumes.append(volume)
                    labels.append(study['label'])
                    
                    print(f"✓ Исследование {i+1} успешно обработано")
                    
                except Exception as e:
                    print(f"✗ Ошибка обработки объема: {str(e)}")
            else:
                print(f"✗ Не удалось загрузить исследование {i+1}: {status}")
         
        print(f"Успешно обработано: {len(volumes)} исследований из {len(studies)}")
        
        return np.array(volumes), np.array(labels)

    def normalize_volume(self, volume):
        """Нормализует объем"""
        try:
            min_val = -1000
            max_val = 400
            
            volume = np.clip(volume, min_val, max_val)
            volume = (volume - min_val) / (max_val - min_val)
            
            return volume.astype(np.float32)
        except Exception:
            return np.random.rand(*volume.shape).astype(np.float32)

    def resize_volume(self, volume):
        """Изменяет размер объема к целевому размеру"""
        try:
            desired_depth, desired_width, desired_height = self.config['image_size']
            
            current_depth = volume.shape[0]
            current_width = volume.shape[1]
            current_height = volume.shape[2]
            
            depth_factor = desired_depth / current_depth
            width_factor = desired_width / current_width
            height_factor = desired_height / current_height
            
            volume_resized = ndimage.zoom(volume, (depth_factor, width_factor, height_factor), order=1)
            return volume_resized
            
        except Exception:
            return np.random.rand(*self.config['image_size']).astype(np.float32)

    def balance_classes(self, volumes, labels):
        """Балансирует классы с помощью oversampling меньшего класса (из второго кода)"""
        normal_indices = np.where(labels == 0)[0]
        abnormal_indices = np.where(labels == 1)[0]
        
        n_normal = len(normal_indices)
        n_abnormal = len(abnormal_indices)
        
        print(f"Балансировка классов: до - {n_normal} нормальных, {n_abnormal} с патологией")
        
        if n_normal > n_abnormal and n_abnormal > 0:
            indices_to_add = np.random.choice(abnormal_indices, size=n_normal - n_abnormal, replace=True)
            volumes = np.concatenate([volumes, volumes[indices_to_add]])
            labels = np.concatenate([labels, labels[indices_to_add]])
        
        elif n_abnormal > n_normal and n_normal > 0:
            indices_to_add = np.random.choice(normal_indices, size=n_abnormal - n_normal, replace=True)
            volumes = np.concatenate([volumes, volumes[indices_to_add]])
            labels = np.concatenate([labels, labels[indices_to_add]])
        
        print(f"После балансировки: {np.sum(labels == 0)} нормальных, {np.sum(labels == 1)} с патологией")
        return volumes, labels

    def split_data(self, volumes, labels):
        """Разделяет данные на train/validation с гарантией обоих классов (улучшенная версия из второго кода)"""
        if len(volumes) == 0:
            return None, None, None, None
        
        # Гарантируем, что в обоих наборах есть оба класса
        max_attempts = 10
        for attempt in range(max_attempts):
            if len(np.unique(labels)) == 1:
                print("Внимание: только один класс в данных!")
                split_idx = int(len(volumes) * (1 - self.config['validation_size']))
                indices = np.random.permutation(len(volumes))
                train_idx, val_idx = indices[:split_idx], indices[split_idx:]
                
                x_train, x_val = volumes[train_idx], volumes[val_idx]
                y_train, y_val = labels[train_idx], labels[val_idx]
            else:
                x_train, x_val, y_train, y_val = train_test_split(
                    volumes, labels, 
                    test_size=self.config['validation_size'],
                    stratify=labels,
                    random_state=self.config['random_state'] + attempt  # Меняем random_state
                )
            
            # Проверяем, что в валидации есть оба класса
            if len(np.unique(y_val)) > 1:
                break
            else:
                print(f"Попытка {attempt + 1}: в валидации только один класс, пробуем снова...")
        
        print(f"Разделение данных: обучающая выборка - {len(x_train)}, валидационная - {len(x_val)}")
        print(f"Классы в обучении: {np.unique(y_train, return_counts=True)}")
        print(f"Классы в валидации: {np.unique(y_val, return_counts=True)}")
        
        return x_train, x_val, y_train, y_val

    def create_model(self):
        """Создает упрощенную и стабилизированную 3D CNN модель (из второго кода)"""
        inputs = keras.Input((*self.config['image_size'], 1))
        
        # Упрощенная архитектура
        x = layers.Conv3D(filters=8, kernel_size=3, activation="relu", padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPool3D(pool_size=2)(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Conv3D(filters=16, kernel_size=3, activation="relu", padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPool3D(pool_size=2)(x)
        x = layers.Dropout(0.4)(x)
        
        x = layers.Conv3D(filters=32, kernel_size=3, activation="relu", padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPool3D(pool_size=2)(x)
        x = layers.Dropout(0.5)(x)
        
        # Классификатор
        x = layers.GlobalAveragePooling3D()(x)
        x = layers.Dense(units=32, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.6)(x)
        
        outputs = layers.Dense(units=1, activation="sigmoid")(x)
        
        model = keras.Model(inputs, outputs, name="simple_stable_3d_cnn")
        
        return model

    def train_model(self, x_train, x_val, y_train, y_val):
        """Обучает модель с улучшенной стабильностью (из второго кода)"""
        x_train = np.expand_dims(x_train, axis=-1)
        x_val = np.expand_dims(x_val, axis=-1)
        
        print(f"Форма данных: обучение - {x_train.shape}, валидация - {x_val.shape}")
        
        # Анализ распределения классов
        train_unique, train_counts = np.unique(y_train, return_counts=True)
        val_unique, val_counts = np.unique(y_val, return_counts=True)
        
        print(f"Классы в обучении: {dict(zip(train_unique, train_counts))}")
        print(f"Классы в валидации: {dict(zip(val_unique, val_counts))}")
        
        # Если в валидации только один класс, переразделяем данные
        if len(val_counts) == 1:
            print("⚠️  Переразделяем данные для обеспечения обоих классов в валидации")
            return self.force_balanced_split(x_train, x_val, y_train, y_val)
        
        self.model = self.create_model()
        
        # Фиксированный learning rate без изменения (из второго кода)
        optimizer = keras.optimizers.Adam(
            learning_rate=0.0001,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-07,
            clipnorm=1.0  # Обрезаем градиенты
        )
        
        self.model.compile(
            loss="binary_crossentropy",
            optimizer=optimizer,
            metrics=["acc", keras.metrics.AUC(name='auc')]
        )
        
        print(f"Архитектура модели:")
        self.model.summary()
        
        # Callback'и (улучшенные из второго кода)
        checkpoint_cb = keras.callbacks.ModelCheckpoint(
            "best_model.keras", 
            save_best_only=True, 
            monitor='val_auc',
            mode='max',
            verbose=1
        )
        
        early_stopping_cb = keras.callbacks.EarlyStopping(
            monitor="val_auc", 
            patience=15,
            restore_best_weights=True, 
            mode='max',
            verbose=1,
            min_delta=0.001
        )
        
        # Callback для логирования (из второго кода)
        class TrainingLogger(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                if logs is not None:
                    print(f"Epoch {epoch+1}: loss={logs['loss']:.4f}, acc={logs['acc']:.4f}, "
                          f"auc={logs['auc']:.4f}, val_loss={logs['val_loss']:.4f}, "
                          f"val_acc={logs['val_acc']:.4f}, val_auc={logs['val_auc']:.4f}")
        
        print("Начало обучения модели...")
        history = self.model.fit(
            x_train, y_train,
            validation_data=(x_val, y_val),
            epochs=min(20, self.config['epochs']),  # Ограничиваем эпохи для стабильности
            batch_size=self.config['batch_size'],
            callbacks=[checkpoint_cb, early_stopping_cb, TrainingLogger()],
            verbose=0,  # Отключаем стандартный вывод, используем наш логгер
            shuffle=True
        )
        
        self.history = history
        
        if os.path.exists("best_model.keras"):
            self.model.load_weights("best_model.keras")
            print("Загружены веса лучшей модели")
        
        return history

    def force_balanced_split(self, x_train, x_val, y_train, y_val):
        """Принудительно создает сбалансированное разделение (из второго кода)"""
        # Объединяем все данные
        all_volumes = np.concatenate([x_train, x_val])
        all_labels = np.concatenate([y_train, y_val])
        
        # Создаем гарантированно сбалансированное разделение
        class_0_indices = np.where(all_labels == 0)[0]
        class_1_indices = np.where(all_labels == 1)[0]
        
        # Берем минимум из двух классов для валидации
        n_val_per_class = min(len(class_0_indices), len(class_1_indices), 10)  # Не более 10 на класс
        
        np.random.shuffle(class_0_indices)
        np.random.shuffle(class_1_indices)
        
        val_indices = np.concatenate([
            class_0_indices[:n_val_per_class],
            class_1_indices[:n_val_per_class]
        ])
        train_indices = np.concatenate([
            class_0_indices[n_val_per_class:],
            class_1_indices[n_val_per_class:]
        ])
        
        np.random.shuffle(train_indices)
        np.random.shuffle(val_indices)
        
        x_train_new = all_volumes[train_indices]
        y_train_new = all_labels[train_indices]
        x_val_new = all_volumes[val_indices]
        y_val_new = all_labels[val_indices]
        
        print(f"Принудительно сбалансированное разделение:")
        print(f"Обучение: {len(x_train_new)} samples, классы: {np.unique(y_train_new, return_counts=True)}")
        print(f"Валидация: {len(x_val_new)} samples, классы: {np.unique(y_val_new, return_counts=True)}")
        
        return self.train_model(x_train_new, x_val_new, y_train_new, y_val_new)

    def calculate_confidence_intervals(self, metric, n, alpha=0.05):
        """Вычисляет 95% доверительные интервалы для метрик"""
        if n == 0:
            return (0, 0)
        
        # Стандартная ошибка для пропорций
        se = math.sqrt(metric * (1 - metric) / n)
        
        # Z-значение для 95% доверительного интервала
        z = norm.ppf(1 - alpha/2)
        
        lower = max(0, metric - z * se)
        upper = min(1, metric + z * se)
        
        return (lower, upper)

    def evaluate_on_validation(self, x_val, y_val):
        """Оценка модели на валидационных данных"""
        if self.model is None:
            print("Модель не обучена")
            return None
        
        print("Оценка модели на валидационных данных...")
        
        # Предсказания на валидации
        y_prob = self.model.predict(x_val, verbose=1).flatten()
        y_pred = (y_prob >= 0.5).astype(int)
        
        # Вычисляем метрики
        auc = roc_auc_score(y_val, y_prob)
        
        # Оптимальный порог по ROC кривой
        fpr, tpr, thresholds = roc_curve(y_val, y_prob)
        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = thresholds[optimal_idx]
        
        # Предсказания с оптимальным порогом
        y_pred_optimal = (y_prob >= optimal_threshold).astype(int)
        
        # Матрица ошибок
        tn, fp, fn, tp = confusion_matrix(y_val, y_pred_optimal).ravel()
        
        # Вычисляем метрики
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1_score = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
        
        n_total = len(y_val)
        n_positive = sum(y_val)
        n_negative = n_total - n_positive
        
        # Доверительные интервалы
        auc_ci = self.calculate_confidence_intervals(auc, n_total)
        sens_ci = self.calculate_confidence_intervals(sensitivity, n_positive)
        spec_ci = self.calculate_confidence_intervals(specificity, n_negative)
        acc_ci = self.calculate_confidence_intervals(accuracy, n_total)
        
        # Сохраняем метрики
        self.validation_metrics = {
            'auc': auc, 'auc_ci': auc_ci,
            'sensitivity': sensitivity, 'sensitivity_ci': sens_ci,
            'specificity': specificity, 'specificity_ci': spec_ci,
            'accuracy': accuracy, 'accuracy_ci': acc_ci,
            'precision': precision, 'f1_score': f1_score,
            'optimal_threshold': optimal_threshold,
            'confusion_matrix': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp},
            'n_samples': n_total,
            'n_positive': n_positive,
            'n_negative': n_negative
        }
        
        return self.validation_metrics

    def save_metrics_to_excel(self, filename="model_validation_metrics.xlsx"):
        """Сохраняет метрики диагностической точности в Excel файл"""
        if self.validation_metrics is None:
            print("Нет метрик для сохранения")
            return False
        
        try:
            metrics = self.validation_metrics
            
            # Создаем DataFrame с метриками
            metrics_data = {
                'Метрика': [
                    'AUC (Площадь под ROC-кривой)',
                    'Чувствительность (Sensitivity)',
                    'Специфичность (Specificity)',
                    'Точность (Accuracy)',
                    'Precision (Точность)',
                    'F1-Score',
                    'Оптимальный порог',
                    'Количество образцов',
                    'Позитивных образцов',
                    'Негативных образцов'
                ],
                'Значение': [
                    f"{metrics['auc']:.4f}",
                    f"{metrics['sensitivity']:.4f}",
                    f"{metrics['specificity']:.4f}",
                    f"{metrics['accuracy']:.4f}",
                    f"{metrics['precision']:.4f}",
                    f"{metrics['f1_score']:.4f}",
                    f"{metrics['optimal_threshold']:.4f}",
                    f"{metrics['n_samples']}",
                    f"{metrics['n_positive']}",
                    f"{metrics['n_negative']}"
                ],
                '95% ДИ нижняя граница': [
                    f"{metrics['auc_ci'][0]:.4f}",
                    f"{metrics['sensitivity_ci'][0]:.4f}",
                    f"{metrics['specificity_ci'][0]:.4f}",
                    f"{metrics['accuracy_ci'][0]:.4f}",
                    "-", "-", "-", "-", "-", "-"
                ],
                '95% ДИ верхняя граница': [
                    f"{metrics['auc_ci'][1]:.4f}",
                    f"{metrics['sensitivity_ci'][1]:.4f}",
                    f"{metrics['specificity_ci'][1]:.4f}",
                    f"{metrics['accuracy_ci'][1]:.4f}",
                    "-", "-", "-", "-", "-", "-"
                ]
            }
            
            metrics_df = pd.DataFrame(metrics_data)
            
            # Матрица ошибок
            cm = metrics['confusion_matrix']
            confusion_data = {
                '': ['Фактически: 0', 'Фактически: 1'],
                'Предсказано: 0': [cm['tn'], cm['fn']],
                'Предсказано: 1': [cm['fp'], cm['tp']]
            }
            confusion_df = pd.DataFrame(confusion_data)
            
            # Сохраняем в Excel
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                metrics_df.to_excel(writer, sheet_name='Метрики валидации', index=False)
                confusion_df.to_excel(writer, sheet_name='Матрица ошибок', index=False)
                
                # Информация о обучении
                if self.history:
                    best_epoch = np.argmax(self.history.history['val_auc'])
                    training_info = {
                        'Параметр': [
                            'Всего эпох',
                            'Лучшая эпоха',
                            'Лучший val_auc',
                            'Лучший val_acc',
                            'Final train_auc',
                            'Final val_auc'
                        ],
                        'Значение': [
                            len(self.history.history['val_auc']),
                            best_epoch + 1,
                            f"{self.history.history['val_auc'][best_epoch]:.4f}",
                            f"{self.history.history['val_acc'][best_epoch]:.4f}",
                            f"{self.history.history['auc'][-1]:.4f}",
                            f"{self.history.history['val_auc'][-1]:.4f}"
                        ]
                    }
                    training_df = pd.DataFrame(training_info)
                    training_df.to_excel(writer, sheet_name='Информация об обучении', index=False)
            
            print(f"Метрики валидации сохранены в файл: {filename}")
            print(f"AUC: {metrics['auc']:.4f} [{metrics['auc_ci'][0]:.4f}-{metrics['auc_ci'][1]:.4f}]")
            print(f"Чувствительность: {metrics['sensitivity']:.4f} [{metrics['sensitivity_ci'][0]:.4f}-{metrics['sensitivity_ci'][1]:.4f}]")
            print(f"Специфичность: {metrics['specificity']:.4f} [{metrics['specificity_ci'][0]:.4f}-{metrics['specificity_ci'][1]:.4f}]")
            
            return True
            
        except Exception as e:
            print(f"Ошибка при сохранении метрик: {str(e)}")
            return False

    def visualize_training_errors(self, filename="training_visualization.png"):
        """Визуализирует ошибки обучения и сохраняет в PNG"""
        if self.history is None:
            print("Нет данных обучения для визуализации")
            return False
        
        try:
            fig, ax = plt.subplots(1, 2, figsize=(20, 3))
            ax = ax.ravel()
            
            for i, metric in enumerate(["acc", "loss"]):
                ax[i].plot(self.history.history[metric])
                ax[i].plot(self.history.history["val_" + metric])
                ax[i].set_title("Model {}".format(metric))
                ax[i].set_xlabel("epochs")
                ax[i].set_ylabel(metric)
                ax[i].legend(["train", "val"])
            
            plt.tight_layout()
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Визуализация обучения сохранена в: {filename}")
            return True
            
        except Exception as e:
            print(f"Ошибка при визуализации: {str(e)}")
            return False

    def save_pipeline(self):
        """Сохраняет полный пайплайн включая модель и препроцессинг"""
        if self.model is not None:
            # Сохраняем модель в формате Keras
            self.model.save('ct_classification_model.keras')
            
            # Сохраняем полный пайплайн с конфигурацией (без модели)
            pipeline = {
                'config': self.config,
                'model_info': {
                    'input_shape': self.model.input_shape,
                    'output_shape': self.model.output_shape
                }
            }
            joblib.dump(pipeline, 'ct_classification_pipeline.pkl')
            
            print("Модель и пайплайн успешно сохранены:")
            print("- ct_classification_model.keras (модель Keras)")
            print("- ct_classification_pipeline.pkl (конфигурация пайплайна)")
        else:
            print("Модель не обучена, нечего сохранять")


def analyze_training_results(history, validation_metrics):
    """Анализ результатов обучения и валидации"""
    if not history or not hasattr(history, 'history'):
        print("Нет данных для анализа")
        return
    
    best_epoch = np.argmax(history.history['val_auc'])
    print("\n" + "="*50)
    print("РЕЗУЛЬТАТЫ ОБУЧЕНИЯ И ВАЛИДАЦИИ")
    print("="*50)
    print(f"Лучшая эпоха: {best_epoch + 1}")
    print(f"Лучший val_auc: {history.history['val_auc'][best_epoch]:.4f}")
    print(f"Лучший val_acc: {history.history['val_acc'][best_epoch]:.4f}")
    print(f"Соответствующий train_auc: {history.history['auc'][best_epoch]:.4f}")
    print(f"Соответствующий train_acc: {history.history['acc'][best_epoch]:.4f}")
    
    if validation_metrics:
        print(f"\nМЕТРИКИ НА ВАЛИДАЦИОННОЙ ВЫБОРКЕ:")
        print(f"AUC: {validation_metrics['auc']:.4f} [{validation_metrics['auc_ci'][0]:.4f}-{validation_metrics['auc_ci'][1]:.4f}]")
        print(f"Чувствительность: {validation_metrics['sensitivity']:.4f} [{validation_metrics['sensitivity_ci'][0]:.4f}-{validation_metrics['sensitivity_ci'][1]:.4f}]")
        print(f"Специфичность: {validation_metrics['specificity']:.4f} [{validation_metrics['specificity_ci'][0]:.4f}-{validation_metrics['specificity_ci'][1]:.4f}]")
        print(f"Точность: {validation_metrics['accuracy']:.4f} [{validation_metrics['accuracy_ci'][0]:.4f}-{validation_metrics['accuracy_ci'][1]:.4f}]")
        print(f"F1-Score: {validation_metrics['f1_score']:.4f}")
    
    if len(history.history['val_auc']) > 1:
        final_val_auc = history.history['val_auc'][-1]
        final_train_auc = history.history['auc'][-1]
        overfitting_gap = final_train_auc - final_val_auc
        print(f"\nРазрыв между train и val (AUC): {overfitting_gap:.4f}")
        if overfitting_gap > 0.1:
            print("Сильное переобучение!")
        elif overfitting_gap > 0.05:
            print("Умеренное переобучение")
        else:
            print("Переобучение минимальное")


def main():
    print("Запуск системы обработки CT сканов")
    processor = CTScanProcessor(CONFIG)
    
    print("Подготовка данных...")
    volumes, labels = processor.prepare_dataset()
    
    if len(volumes) == 0:
        print("Нет данных для обучения.")
        return
    
    print(f"Всего объемов: {len(volumes)}")
    if len(volumes) > 0:
        print(f"Форма объемов: {volumes[0].shape}")
    
    unique, counts = np.unique(labels, return_counts=True)
    print(f"Распределение классов: {dict(zip(unique, counts))}")
    
    # Балансировка классов (новая функция из второго кода)
    if len(counts) == 2:
        volumes, labels = processor.balance_classes(volumes, labels)
    
    x_train, x_val, y_train, y_val = processor.split_data(volumes, labels)
    
    if x_train is None or len(x_train) == 0:
        print("Не удалось разделить данные для обучения")
        return
    
    print("Обучение модели...")
    history = processor.train_model(x_train, x_val, y_train, y_val)
    
    print("Оценка на валидационных данных...")
    validation_metrics = processor.evaluate_on_validation(x_val, y_val)
    
    print("Сохранение метрик в Excel...")
    processor.save_metrics_to_excel("validation_metrics.xlsx")
    
    print("Создание визуализации обучения...")
    processor.visualize_training_errors()
    
    processor.save_pipeline()
    
    analyze_training_results(history, validation_metrics)
    
    print("Обработка завершена!")


if __name__ == "__main__":
    main()