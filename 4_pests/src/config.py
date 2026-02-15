import torch

class Config:
    # Пути
    data_dir = "data/vaid"               # основная папка с данными
    train_dir = None                      # если данные разбиты на train/test, иначе определяется по меткам
    model_save_path = "models/best_model.pth"
    reports_dir = "reports"

    # Параметры аудио
    sample_rate = 22050                    # частота дискретизации (если нужно ресемплировать)
    duration = 2.0                          # длина сигнала в секундах (все файлы будут обрезаны/дополнены до этой длины)
    n_mels = 64                              # число мел-каналов для спектрограммы
    use_spectrogram = False                  # False -> raw сигнал, True -> мел-спектрограмма
    transform_type = "raw"                    # "raw" или "melspectrogram"

    # Параметры обучения
    batch_size = 32
    epochs = 5
    learning_rate = 1e-3
    weight_decay = 1e-4
    n_folds = 5                               # число фолдов для кросс-валидации
    random_seed = 42

    # Параметры модели
    model_type = "cnn1d"                       # "cnn1d" или "transformer"
    num_classes = 2

    # Для CNN1D
    cnn_channels = [16, 32, 64, 128]
    kernel_size = 7
    dropout_cnn = 0.3

    # Для Transformer
    transformer_d_model = 128
    transformer_nhead = 8
    transformer_num_layers = 4
    transformer_dim_feedforward = 256
    dropout_transformer = 0.3
    max_seq_len = 1000                          # длина последовательности (после возможного даунсэмплинга)

    # Устройство
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")