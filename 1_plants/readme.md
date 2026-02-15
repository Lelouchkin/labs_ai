# Классификация состояния растений по мультиспектральным снимкам с дронов

Данный проект решает задачу многоклассовой классификации состояния растений (здоровое/больное, стресс от засухи/удобрений и т.п.) на основе мультиспектральных изображений.  
Используется свёрточная нейронная сеть EfficientNet (предобученная на ImageNet) и датасет [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset).

## Возможности
- Загрузка и предобработка изображений (ресайз, нормализация, аугментация)
- Обучение модели с валидацией и сохранением лучшей версии
- Расчёт метрик: accuracy, precision, recall, F1-score (micro, macro), построение confusion matrix
- Визуализация процесса обучения и результатов
- Инференс на одном изображении

## Установка
1. Клонируйте репозиторий или скопируйте файлы в папку `C:\a_labs_ai\1_plants`.
2. Создайте виртуальное окружение и установите зависимости:
   ```bash
   cd C:\a_labs_ai\1_plants
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt

## запуск
python run_training.py --data_dir data/plantvillage/raw/color --model_dir models --reports_dir reports 
python run_inference.py --image_path путь_к_изображению.jpg --model_path models/best_model.pth

cd C:\a_labs_ai\3_satellite
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt