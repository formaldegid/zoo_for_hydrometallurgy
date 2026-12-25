from pathlib import Path
import json
import subprocess
import pandas as pd
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QTableWidget, QTableWidgetItem, QTabWidget,
    QComboBox, QCheckBox, QListWidget, QListWidgetItem, QMessageBox, QProgressBar,
    QLineEdit, QFormLayout, QGroupBox, QSplitter, QTextEdit, QPlainTextEdit, QScrollArea)
from .data_service import load_dataset, analyze_dataset, infer_task, prepare_data
from .models.registry import available_models
from .experiment_manager import run_zoo, choose_winner
from .storage import save_experiment, load_app_settings, save_app_settings
from .scientific_data import ScientificCatalog, safe_extract, import_table, inspect_structure, TABLE_EXTS, STRUCT_EXTS
from .zenodo import ZenodoClient
from .adsmt import AdsMTManager, ADS_MT_REPOSITORY, ADS_MT_ARTICLE_DOI
from .adsmt_runtime import (AdsMTRuntime, AdsMTRuntimeError, DATASETS as ADSMT_TRAIN_DATASETS,
                            ENCODERS as ADSMT_ENCODERS, PRETRAIN_ENCODERS as ADSMT_PRETRAIN_ENCODERS,
                            detect_adsmt_mode)

class TrainingThread(QThread):
    completed = Signal(object, object, object)
    progress = Signal(int, int, str)
    failed = Signal(str)
    def __init__(self, prepared, task, keys):
        super().__init__()
        self.prepared, self.task, self.keys = prepared, task, keys
    def run(self):
        try:
            results, errors = run_zoo(self.prepared, self.task, self.keys,
                progress_callback=lambda done, total, key: self.progress.emit(done, total, key))
            winner, metric = choose_winner(results, self.task)
            self.completed.emit(results, errors, (winner, metric))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")

class AdsMTDownloadThread(QThread):
    """Download and unpack an AdsMT dataset without blocking the GUI."""
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, manager, filename):
        super().__init__()
        self.manager = manager
        self.filename = filename

    def run(self):
        try:
            self.completed.emit(self.manager.download_dataset(self.filename))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class AdsMTRuntimeThread(QThread):
    """Run long AdsMT/WSL commands without freezing the desktop UI."""
    output_line = Signal(str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, runtime, command):
        super().__init__()
        self.runtime = runtime
        self.command = command

    def run(self):
        try:
            code = self.runtime.run(self.command, on_output=self.output_line.emit)
            self.completed.emit(code)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Зоопарк ИИ — адсорбция газов на 2D-материалах")
        self.resize(1280, 820)
        self.df = None
        self.prepared = None
        self.results = {}
        self.errors = {}
        self.winner = None
        self.selection_metric = None
        self.experiment_dir = None

        # First workspace: data preparation, model zoo, training, results and AdsMT.
        # Keep `self.tabs` as the model-workspace tabs because existing navigation
        # callbacks use it to move between steps 1-4.
        self.main_tabs = QTabWidget()
        self.tabs = QTabWidget()
        self.main_tabs.addTab(self.tabs, "Моделирование")
        self.setCentralWidget(self.main_tabs)

        self._build_data_tab()
        self._build_zoo_tab()
        self._build_train_tab()
        self._build_results_tab()
        self._build_adsmt_tab()

        # Second workspace combines the old tabs 5 and 6: source schema / adapter
        # description and the actual searchable local + Zenodo catalog.
        self._build_scientific_data_area()
        self.statusBar().showMessage("Готово к загрузке датасета")

    @staticmethod
    def _readable_command(command):
        """Скрыть base64-полезную нагрузку в отображаемой команде."""
        import re as _re
        import base64 as _b64
        text = " ".join(command)
        def _replace(match):
            token = match.group(1)
            try:
                decoded = _b64.b64decode(token).decode("utf-8", errors="replace")
                return f"<скрипт {len(decoded)} символов>"
            except Exception:
                return match.group(0)
        return _re.sub(r"echo ([A-Za-z0-9+/=]+) \| base64 -d \| bash", _replace, text)

    def _build_data_tab(self):
        w = QWidget(); layout = QVBoxLayout(w)
        bar = QHBoxLayout()
        self.file_label = QLabel("Датасет не загружен")
        load = QPushButton("Загрузить CSV / Excel / JSON"); load.clicked.connect(self.load_file)
        demo = QPushButton("Создать демонстрационный набор (2D адсорбция)"); demo.clicked.connect(self.load_demo)
        bar.addWidget(load); bar.addWidget(demo); bar.addWidget(self.file_label, 1)
        layout.addLayout(bar)
        self.data_summary = QLabel("Загрузите таблицу, чтобы увидеть её структуру.")
        layout.addWidget(self.data_summary)
        self.data_table = QTableWidget(); layout.addWidget(self.data_table, 1)
        self.tabs.addTab(w, "1. Данные")

    def _build_zoo_tab(self):
        w = QWidget(); layout = QVBoxLayout(w)
        form = QFormLayout()
        self.target_combo = QComboBox()
        self.task_combo = QComboBox(); self.task_combo.addItem("Автоопределение", "auto")
        self.task_combo.addItem("Регрессия", "regression"); self.task_combo.addItem("Классификация", "classification")
        self.test_size = QComboBox()
        for v in [("20%", .2), ("25%", .25), ("30%", .3)]: self.test_size.addItem(v[0], v[1])
        self.imbalance = QCheckBox("Оверсэмплинг тренировочной выборки при дисбалансе"); self.imbalance.setChecked(True)
        form.addRow("Целевая переменная:", self.target_combo)
        form.addRow("Тип задачи:", self.task_combo)
        form.addRow("Размер тестовой выборки:", self.test_size)
        form.addRow("", self.imbalance)
        layout.addLayout(form)
        self.model_list = QListWidget()
        self.target_combo.currentTextChanged.connect(self._refresh_models)
        self.task_combo.currentIndexChanged.connect(self._refresh_models)
        layout.addWidget(QLabel("Выберите модели для конкурентного запуска:"))
        layout.addWidget(self.model_list, 1)
        buttons = QHBoxLayout()
        select_all = QPushButton("Выбрать все"); select_all.clicked.connect(self.select_all_models)
        prepare = QPushButton("Подготовить задачу"); prepare.clicked.connect(self.prepare_task)
        buttons.addWidget(select_all); buttons.addWidget(prepare)
        layout.addLayout(buttons)
        self.tabs.addTab(w, "2. Зоопарк моделей")

    def _build_train_tab(self):
        w = QWidget(); layout = QVBoxLayout(w)
        self.train_info = QLabel("Сначала подготовьте задачу на вкладке «Зоопарк моделей».")
        self.progress = QProgressBar()
        self.progress_label = QLabel("Ожидание")
        self.train_button = QPushButton("Запустить конкурентное обучение"); self.train_button.clicked.connect(self.start_training)
        layout.addWidget(self.train_info); layout.addWidget(self.progress); layout.addWidget(self.progress_label)
        layout.addWidget(self.train_button); layout.addStretch()
        self.tabs.addTab(w, "3. Обучение")

    def _build_results_tab(self):
        w = QWidget(); layout = QVBoxLayout(w)
        self.results_table = QTableWidget()
        self.results_text = QTextEdit(); self.results_text.setReadOnly(True)
        save = QPushButton("Сохранить эксперимент и лучшую модель"); save.clicked.connect(self.save_results)
        layout.addWidget(self.results_table, 2); layout.addWidget(self.results_text, 1); layout.addWidget(save)
        self.tabs.addTab(w, "4. Результаты")

    def _catalog(self):
        root = Path.home() / ".rare_earth_ai_zoo" / "catalog"
        return ScientificCatalog(root)

    def _build_scientific_data_area(self):
        """Combined workspace for source adapters and the scientific catalog."""
        page = QWidget()
        outer = QVBoxLayout(page)
        splitter = QSplitter(Qt.Orientation.Vertical)

        source_box = QGroupBox("Источники и структура научных данных")
        source_layout = QVBoxLayout(source_box)
        source_layout.addWidget(QLabel(
            "Здесь описана схема нормализации научных записей; сами файлы "
            "ищутся, импортируются и учитываются в каталоге ниже."
        ))
        self.source_text = QTextEdit()
        self.source_text.setReadOnly(True)
        self.source_text.setPlainText(
            "Поля записи для задачи газовой адсорбции на 2D-материалах:\n"
            "• источник, URL, DOI и лицензия\n"
            "• структура слоистого материала (CIF/POSCAR/ASE) и состояние поверхности\n"
            "• газовая молекула и её атомистическая структура\n"
            "• энергия адсорбции (eV) и единое соглашение о знаке\n"
            "• метод DFT и параметры расчёта: функционал, vdW, U, cutoff, k-points, spin\n"
            "• геометрия: число слоёв, дефекты/допанты, strain, coverage, вакуум\n"
            "• происхождение: DFT / эксперимент / оцифровка, ссылка на публикацию\n\n"
            "Для AdsMT одной табличной строки недостаточно: нужны структуры поверхности и газа "
            "и корректно рассчитанная энергия. Импорт CSV/XLSX остаётся полезным для baseline-моделей."
        )
        source_layout.addWidget(self.source_text)
        splitter.addWidget(source_box)

        catalog_box = QGroupBox("Каталог научных данных")
        catalog_layout = QVBoxLayout(catalog_box)
        top = QHBoxLayout()
        self.catalog_search = QLineEdit()
        self.catalog_search.setPlaceholderText("Поиск на Zenodo: 2D materials, gas adsorption, MoS2, NO2...")
        search = QPushButton("Найти на Zenodo")
        search.clicked.connect(self.search_zenodo)
        local = QPushButton("Импортировать файлы")
        local.clicked.connect(self.import_scientific_files)
        archive = QPushButton("Распаковать архив")
        archive.clicked.connect(self.import_scientific_archive)
        top.addWidget(self.catalog_search, 1)
        top.addWidget(search)
        top.addWidget(local)
        top.addWidget(archive)
        catalog_layout.addLayout(top)

        content = QSplitter(Qt.Orientation.Horizontal)
        self.catalog_results = QListWidget()
        self.catalog_results.itemSelectionChanged.connect(self.show_catalog_record)
        self.catalog_details = QTextEdit()
        self.catalog_details.setReadOnly(True)
        content.addWidget(self.catalog_results)
        content.addWidget(self.catalog_details)
        content.setStretchFactor(0, 1)
        content.setStretchFactor(1, 2)
        catalog_layout.addWidget(QLabel("Результаты поиска / локальные записи:"))
        catalog_layout.addWidget(content, 1)

        row = QHBoxLayout()
        self.catalog_download = QPushButton("Скачать выбранный файл Zenodo")
        self.catalog_download.clicked.connect(self.download_zenodo_file)
        self.catalog_refresh = QPushButton("Обновить локальный каталог")
        self.catalog_refresh.clicked.connect(self.refresh_catalog)
        row.addWidget(self.catalog_download)
        row.addWidget(self.catalog_refresh)
        catalog_layout.addLayout(row)
        splitter.addWidget(catalog_box)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 4)

        outer.addWidget(splitter)
        self._zenodo_records = {}
        self._selected_zenodo = None
        self.refresh_catalog()
        self.main_tabs.addTab(page, "Научные данные")

    def _build_adsmt_tab(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.addWidget(QLabel(
            "AdsMT — мультимодальная модель для предсказания глобальной энергии "
            "адсорбции (GMAE) по графу поверхности и признакам молекулы. "
            "Она близка к задаче адсорбции газов на слоистых 2D-материалах, "
            "но исходные benchmark-датасеты AdsMT не являются датасетом нашего проекта."
        ))
        layout.addWidget(QLabel(f"Статья DOI: {ADS_MT_ARTICLE_DOI} | Код: {ADS_MT_REPOSITORY}"))

        try:
            mode = detect_adsmt_mode()
            self.adsmt_mode_label = QLabel(
                "Платформенный сценарий: " +
                ("Windows → WSL2. Команды AdsMT выполняются внутри выбранного Linux-дистрибутива." if mode == "wsl"
                 else "Linux. Команды AdsMT выполняются нативно через bash.")
            )
        except AdsMTRuntimeError as exc:
            mode = None
            self.adsmt_mode_label = QLabel(str(exc))
        self.adsmt_mode = mode
        self.adsmt_mode_label.setWordWrap(True)
        layout.addWidget(self.adsmt_mode_label)

        settings = load_app_settings()
        if not isinstance(settings, dict):
            settings = {}
        saved_repo_path = settings.get("adsmt_repo_path", "~/AdsMT")
        saved_distro = settings.get("adsmt_distro", "RareEarthAI-Ubuntu2204")
        saved_conda_env = settings.get("adsmt_conda_env", "adsmt")

        settings_box = QGroupBox("Среда оригинального AdsMT")
        settings_form = QFormLayout(settings_box)
        repo_row = QHBoxLayout()
        self.adsmt_repo_path = QLineEdit(saved_repo_path)
        self.adsmt_repo_path.editingFinished.connect(self._save_adsmt_settings)
        if mode == "wsl":
            self.adsmt_repo_path.setPlaceholderText("~/AdsMT (WSL) или C:/Users/.../AdsMT (Windows)")
        else:
            self.adsmt_repo_path.setPlaceholderText("~/AdsMT или /home/user/AdsMT")
        repo_browse = QPushButton("Обзор…")
        repo_browse.clicked.connect(self.browse_adsmt_repository)
        repo_row.addWidget(self.adsmt_repo_path, 1)
        repo_row.addWidget(repo_browse)
        settings_form.addRow("Папка репозитория:", repo_row)

        self.adsmt_distro = QLineEdit(saved_distro)
        self.adsmt_conda_env = QLineEdit(saved_conda_env)
        self.adsmt_distro.editingFinished.connect(self._save_adsmt_settings)
        self.adsmt_conda_env.editingFinished.connect(self._save_adsmt_settings)
        distro_label = QLabel("WSL-дистрибутив (Windows):")
        distro_visible = mode == "wsl"
        distro_label.setVisible(distro_visible)
        self.adsmt_distro.setVisible(distro_visible)
        settings_form.addRow(distro_label, self.adsmt_distro)
        settings_form.addRow("Имя Conda-среды:", self.adsmt_conda_env)
        layout.addWidget(settings_box)

        if mode == "wsl":
            deploy_box = QGroupBox("Первоначальная настройка Windows")
            deploy_layout = QVBoxLayout(deploy_box)
            deploy_note = QLabel(
                "Мастер установит/обновит WSL2, создаст отдельный Ubuntu 22.04, "
                "развернёт репозиторий AdsMT и подготовит Conda-среду. "
                "Существующие WSL-дистрибутивы не удаляются и не переустанавливаются. "
                "Может потребоваться подтверждение UAC и перезапуск Windows. "
                "Для CUDA нужен драйвер NVIDIA в Windows; Linux-драйвер в WSL не устанавливается."
            )
            deploy_note.setWordWrap(True)
            self.adsmt_deploy_btn = QPushButton("Автоматически установить WSL2 + Ubuntu + AdsMT")
            self.adsmt_deploy_btn.clicked.connect(self.deploy_adsmt_wsl)
            deploy_layout.addWidget(deploy_note)
            deploy_layout.addWidget(self.adsmt_deploy_btn)
            self.adsmt_collect_diag_btn = QPushButton("Собрать диагностический отчёт WSL")
            self.adsmt_collect_diag_btn.clicked.connect(self.collect_adsmt_diagnostics)
            deploy_layout.addWidget(self.adsmt_collect_diag_btn)
            layout.addWidget(deploy_box)

        runtime_box = QGroupBox("Подготовка среды и запуск")
        runtime_layout = QVBoxLayout(runtime_box)
        runtime_row = QHBoxLayout()
        self.adsmt_setup_btn = QPushButton("Создать Conda-среду из env.yml")
        self.adsmt_setup_btn.clicked.connect(self.setup_adsmt_environment)
        self.adsmt_diag_btn = QPushButton("Проверить среду / CUDA")
        self.adsmt_diag_btn.clicked.connect(self.diagnose_adsmt)
        self.adsmt_upstream_download_btn = QPushButton("Скачать наборы в репозиторий AdsMT")
        self.adsmt_upstream_download_btn.clicked.connect(self.download_adsmt_upstream_datasets)
        runtime_row.addWidget(self.adsmt_setup_btn)
        runtime_row.addWidget(self.adsmt_diag_btn)
        runtime_row.addWidget(self.adsmt_upstream_download_btn)
        runtime_layout.addLayout(runtime_row)

        train_form = QFormLayout()
        self.adsmt_train_dataset = QComboBox()
        self.adsmt_train_dataset.addItems(ADSMT_TRAIN_DATASETS)
        self.adsmt_train_encoder = QComboBox()
        self.adsmt_train_encoder.addItems(ADSMT_ENCODERS)
        self.adsmt_pretrain_encoder = QComboBox()
        self.adsmt_pretrain_encoder.addItems(ADSMT_PRETRAIN_ENCODERS)
        self.adsmt_finetune_dataset = QComboBox()
        self.adsmt_finetune_dataset.addItems(ADSMT_TRAIN_DATASETS)
        self.adsmt_finetune_encoder = QComboBox()
        self.adsmt_finetune_encoder.addItems(ADSMT_PRETRAIN_ENCODERS)
        self.adsmt_checkpoint = QLineEdit()
        self.adsmt_checkpoint.setPlaceholderText("Linux/WSL-путь или путь Windows к checkpoint .pt")
        self.adsmt_attention_config = QLineEdit("configs/Alloy-GMAE/gemnet-oc.yml")
        self.adsmt_attention_config.setPlaceholderText("Конфигурация внутри репозитория AdsMT")
        checkpoint_row = QHBoxLayout()
        checkpoint_row.addWidget(self.adsmt_checkpoint, 1)
        checkpoint_browse = QPushButton("Обзор…")
        checkpoint_browse.clicked.connect(self.browse_adsmt_checkpoint)
        checkpoint_row.addWidget(checkpoint_browse)
        train_form.addRow("Энкодер для pretraining:", self.adsmt_pretrain_encoder)
        train_form.addRow("Датасет для обучения с нуля:", self.adsmt_train_dataset)
        train_form.addRow("Энкодер:", self.adsmt_train_encoder)
        train_form.addRow("Датасет для fine-tuning:", self.adsmt_finetune_dataset)
        train_form.addRow("Энкодер fine-tuning:", self.adsmt_finetune_encoder)
        train_form.addRow("Checkpoint:", checkpoint_row)
        train_form.addRow("Конфигурация cross-attention:", self.adsmt_attention_config)
        runtime_layout.addLayout(train_form)

        action_row = QHBoxLayout()
        self.adsmt_pretrain_btn = QPushButton("Предобучить энкодер")
        self.adsmt_pretrain_btn.clicked.connect(self.pretrain_adsmt)
        self.adsmt_train_btn = QPushButton("Обучить модель с нуля")
        self.adsmt_train_btn.clicked.connect(self.train_adsmt)
        self.adsmt_finetune_btn = QPushButton("Запустить fine-tuning")
        self.adsmt_finetune_btn.clicked.connect(self.finetune_adsmt)
        self.adsmt_attention_btn = QPushButton("Рассчитать cross-attention")
        self.adsmt_attention_btn.clicked.connect(self.analyze_adsmt_attention)
        action_row.addWidget(self.adsmt_pretrain_btn)
        action_row.addWidget(self.adsmt_train_btn)
        action_row.addWidget(self.adsmt_finetune_btn)
        action_row.addWidget(self.adsmt_attention_btn)
        runtime_layout.addLayout(action_row)
        layout.addWidget(runtime_box)

        self.adsmt_runtime_output = QPlainTextEdit()
        self.adsmt_runtime_output.setReadOnly(True)
        self.adsmt_runtime_output.setPlaceholderText(
            "Здесь появятся диагностические сообщения и журнал выполнения AdsMT."
        )
        layout.addWidget(QLabel("Журнал AdsMT:"))
        layout.addWidget(self.adsmt_runtime_output, 2)

        self.adsmt_info = QTextEdit()
        self.adsmt_info.setReadOnly(True)
        self.adsmt_info.setMaximumHeight(150)
        self.adsmt_info.setPlainText(
            "Оригинальные benchmark-наборы AdsMT: Alloy-GMAE, FG-GMAE и OCD-GMAE "
            "для обучения; OC20-LMAE — для предварительного обучения. Они созданы "
            "из данных по каталитическим поверхностям и adsorbate-парам, поэтому "
            "не заменяют специализированный набор для слоистых 2D-материалов и газов.\n"
            "Для нашей задачи потребуются атомистические структуры поверхности и газа "
            "и согласованные DFT-значения энергии адсорбции. Текущий demo-набор "
            "помечен как SYNTHETIC и подходит только для проверки интерфейса."
        )
        layout.addWidget(self.adsmt_info)

        zenodo_box = QGroupBox("Данные AdsMT на Zenodo")
        zenodo_layout = QHBoxLayout(zenodo_box)
        self.adsmt_dataset = QComboBox()
        for name in AdsMTManager.DATASETS:
            self.adsmt_dataset.addItem(name)
        self.adsmt_meta_btn = QPushButton("Получить метаданные")
        self.adsmt_meta_btn.clicked.connect(self.load_adsmt_metadata)
        self.adsmt_download_btn = QPushButton("Скачать и распаковать выбранный датасет")
        self.adsmt_download_btn.clicked.connect(self.download_adsmt_dataset)
        zenodo_layout.addWidget(QLabel("Датасет:"))
        zenodo_layout.addWidget(self.adsmt_dataset, 1)
        zenodo_layout.addWidget(self.adsmt_meta_btn)
        zenodo_layout.addWidget(self.adsmt_download_btn)
        layout.addWidget(zenodo_box)

        self.adsmt_manager = AdsMTManager(Path.home() / ".rare_earth_ai_zoo" / "datasets")
        self._adsmt_runtime_buttons = [
            self.adsmt_setup_btn, self.adsmt_diag_btn, self.adsmt_upstream_download_btn,
            self.adsmt_pretrain_btn, self.adsmt_train_btn, self.adsmt_finetune_btn,
            self.adsmt_attention_btn,
        ]
        self.adsmt_runtime_thread = None
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(w)
        self.tabs.addTab(scroll, "AdsMT")

    def deploy_adsmt_wsl(self):
        """Launch the bundled Windows/WSL deployment wizard in a separate console."""
        if self.adsmt_mode != "wsl":
            QMessageBox.information(self, "Развёртывание AdsMT", "Автоматический мастер предназначен для Windows + WSL2.")
            return
        script = Path(__file__).resolve().parents[2] / "scripts" / "install_adsmt_wsl.ps1"
        if not script.is_file():
            QMessageBox.warning(
                self, "Мастер установки не найден",
                f"Не найден файл:\n{script}\n\n"
                "Убедитесь, что папка scripts поставляется вместе с приложением."
            )
            return
        try:
            args = [
                "powershell.exe", "-NoLogo", "-NoProfile",
                "-ExecutionPolicy", "Bypass", "-File", str(script),
            ]
            subprocess.Popen(
                args,
                creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось запустить установщик", str(exc))
            return

        #self.adsmt_distro.setText("RareEarthAI-Ubuntu2204")
        #self.adsmt_repo_path.setText("~/AdsMT")
        #self.adsmt_conda_env.setText("adsmt")
        self.statusBar().showMessage("Запущен мастер первоначальной настройки AdsMT")
        QMessageBox.information(
            self, "Мастер развёртывания запущен",
            "Откроется окно PowerShell. Подтвердите запрос UAC. "
            "При необходимости мастер запросит перезапуск Windows и продолжит установку после входа в систему.\n\n"
            "По завершении вернитесь в эту вкладку и нажмите «Проверить среду / CUDA». "
            "Установка окружения не скачивает веса модели и не запускает обучение. "
            "Для GPU-ускорения заранее установите совместимый драйвер NVIDIA в Windows."
        )

    def collect_adsmt_diagnostics(self):
        """Launch the read-only Windows/WSL diagnostic collector."""
        if self.adsmt_mode != "wsl":
            QMessageBox.information(self, "Диагностика WSL", "Отчёт WSL можно собрать только в Windows.")
            return
        script = Path(__file__).resolve().parents[2] / "scripts" / "collect_adsmt_diagnostics.ps1"
        if not script.is_file():
            QMessageBox.warning(self, "Скрипт не найден", f"Не найден файл:\n{script}")
            return
        try:
            args = [
                "powershell.exe", "-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass",
                "-File", str(script), "-DistroName", self.adsmt_distro.text().strip() or "RareEarthAI-Ubuntu2204",
            ]
            subprocess.Popen(args, creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось собрать отчёт", f"{type(exc).__name__}: {exc}")
            return
        QMessageBox.information(
            self, "Диагностика запущена",
            "Откроется окно PowerShell. Отчёт будет сохранён в "
            "%LOCALAPPDATA%\\RareEarthAIZoo\\logs\\adsmt-diagnostics-*.txt. "
            "Скрипт только собирает сведения и не изменяет WSL."
        )

    def _load_adsmt_settings_dict(self):
        settings = load_app_settings()
        return settings if isinstance(settings, dict) else {}

    def _save_adsmt_settings(self):
        if not hasattr(self, "adsmt_repo_path"):
            return
        repo_path = self.adsmt_repo_path.text().strip()
        if not repo_path:
            self.statusBar().showMessage("Путь к репозиторию AdsMT не задан; сохранение пропущено.")
            return
        settings = self._load_adsmt_settings_dict()
        settings["adsmt_repo_path"] = repo_path
        if hasattr(self, "adsmt_distro"):
            distro = self.adsmt_distro.text().strip()
            if distro:
                settings["adsmt_distro"] = distro
        if hasattr(self, "adsmt_conda_env"):
            env_name = self.adsmt_conda_env.text().strip()
            if env_name:
                settings["adsmt_conda_env"] = env_name
        try:
            save_app_settings(settings)
        except OSError as exc:
            self.statusBar().showMessage(f"Не удалось сохранить настройки AdsMT: {exc}")

    def browse_adsmt_repository(self):
        current = self.adsmt_repo_path.text().strip()
        start_dir = current if current and not current.startswith("~") and Path(current).exists() else str(Path.home())
        selected = QFileDialog.getExistingDirectory(self, "Выберите папку репозитория AdsMT", start_dir)
        if selected:
            self.adsmt_repo_path.setText(selected)
            self._save_adsmt_settings()

    def browse_adsmt_checkpoint(self):
        selected, _ = QFileDialog.getOpenFileName(
            self, "Выберите checkpoint AdsMT", "", "Checkpoint (*.pt *.pth);;Все файлы (*)"
        )
        if selected:
            self.adsmt_checkpoint.setText(selected)

    def _create_adsmt_runtime(self):
        if self.adsmt_mode is None:
            raise AdsMTRuntimeError("Запуск AdsMT поддерживается только в Windows + WSL2 или Linux.")
        return AdsMTRuntime(
            self.adsmt_repo_path.text(), mode=self.adsmt_mode,
            distro=self.adsmt_distro.text(), conda_env=self.adsmt_conda_env.text(),
        )

    def _run_adsmt_action(self, action_title, command_factory):
        if self.adsmt_runtime_thread is not None and self.adsmt_runtime_thread.isRunning():
            QMessageBox.information(self, "AdsMT", "Другая команда AdsMT уже выполняется.")
            return
        try:
            runtime = self._create_adsmt_runtime()
            command = command_factory(runtime)
        except Exception as exc:
            QMessageBox.warning(self, "Настройка AdsMT", f"{type(exc).__name__}: {exc}")
            return

        self.adsmt_runtime_output.appendPlainText(f"\n=== {action_title} ===")
        self.adsmt_runtime_output.appendPlainText("Команда: " + self._readable_command(command))
        self.adsmt_runtime_output.appendPlainText("Выполнение запущено…")
        for button in self._adsmt_runtime_buttons:
            button.setEnabled(False)
        self.adsmt_runtime_thread = AdsMTRuntimeThread(runtime, command)
        self.adsmt_runtime_thread.output_line.connect(self.adsmt_runtime_output.appendPlainText)
        self.adsmt_runtime_thread.completed.connect(self._adsmt_command_completed)
        self.adsmt_runtime_thread.failed.connect(self._adsmt_command_failed)
        self.adsmt_runtime_thread.start()
        self.statusBar().showMessage(f"AdsMT: {action_title}")

    def _finish_adsmt_action(self):
        for button in self._adsmt_runtime_buttons:
            button.setEnabled(True)

    def _adsmt_command_completed(self, exit_code):
        self._finish_adsmt_action()
        try:
            numeric_code = int(exit_code)
        except (TypeError, ValueError, OverflowError):
            numeric_code = None
        if numeric_code == 0:
            status = "успешно завершена"
        elif numeric_code is None:
            status = f"завершена с неизвестным кодом {exit_code!r}"
        else:
            dword = numeric_code & 0xFFFFFFFF
            status = f"завершена с кодом {numeric_code} (DWORD 0x{dword:08X})"
            self.adsmt_runtime_output.appendPlainText(
                "Подсказка: код возврата сам по себе не устанавливает причину сбоя. "
                "Проверьте текст stderr выше и состояние WSL-дистрибутива."
            )
        self.adsmt_runtime_output.appendPlainText(f"Команда AdsMT {status}.")
        self.statusBar().showMessage(f"AdsMT: {status}")

    def _adsmt_command_failed(self, message):
        self._finish_adsmt_action()
        self.adsmt_runtime_output.appendPlainText("ОШИБКА: " + message)
        QMessageBox.critical(self, "Ошибка запуска AdsMT", message)
        self.statusBar().showMessage("Ошибка AdsMT")

    def setup_adsmt_environment(self):
        self._run_adsmt_action(
            "Создание Conda-среды", lambda runtime: runtime.environment_setup_command()
        )

    def diagnose_adsmt(self):
        self._run_adsmt_action("Диагностика AdsMT / CUDA", lambda runtime: runtime.diagnostic_command())

    def download_adsmt_upstream_datasets(self):
        self._run_adsmt_action(
            "Загрузка исходных наборов AdsMT", lambda runtime: runtime.download_command()
        )

    def pretrain_adsmt(self):
        encoder = self.adsmt_pretrain_encoder.currentText()
        self._run_adsmt_action(
            f"Pretraining: {encoder}", lambda runtime: runtime.pretrain_command(encoder)
        )

    def train_adsmt(self):
        dataset = self.adsmt_train_dataset.currentText()
        encoder = self.adsmt_train_encoder.currentText()
        self._run_adsmt_action(
            f"Обучение с нуля: {dataset} / {encoder}",
            lambda runtime: runtime.train_command(dataset, encoder),
        )

    def finetune_adsmt(self):
        dataset = self.adsmt_finetune_dataset.currentText()
        encoder = self.adsmt_finetune_encoder.currentText()
        checkpoint = self.adsmt_checkpoint.text().strip()
        self._run_adsmt_action(
            f"Fine-tuning: {dataset} / {encoder}",
            lambda runtime: runtime.finetune_command(dataset, encoder, checkpoint),
        )

    def analyze_adsmt_attention(self):
        config = self.adsmt_attention_config.text().strip()
        checkpoint = self.adsmt_checkpoint.text().strip()
        self._run_adsmt_action(
            "Cross-attention analysis",
            lambda runtime: runtime.attention_command(config, checkpoint),
        )

    def search_zenodo(self):
        query = self.catalog_search.text().strip()
        if not query:
            QMessageBox.information(self, "Поиск", "Введите поисковый запрос."); return
        try:
            records = ZenodoClient().search(query)
            self._zenodo_records = {"zenodo:" + r['id']: r for r in records}
            self.catalog_results.clear()
            for key, rec in self._zenodo_records.items():
                item = QListWidgetItem(f"{rec['title']}  |  DOI: {rec['doi'] or 'нет'}")
                item.setData(Qt.ItemDataRole.UserRole, key); self.catalog_results.addItem(item)
            self.catalog_details.setPlainText(f"Найдено записей: {len(records)}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка Zenodo", f"{type(exc).__name__}: {exc}")

    def show_catalog_record(self):
        items = self.catalog_results.selectedItems()
        if not items: return
        key = items[0].data(Qt.ItemDataRole.UserRole)
        self._selected_zenodo = key
        if key in self._zenodo_records:
            rec = self._zenodo_records[key]
            if key.startswith("local:"):
                self.catalog_details.setPlainText(json.dumps(rec, ensure_ascii=False, indent=2))
            else:
                self.catalog_details.setPlainText(
                    f"{rec['title']}\nDOI: {rec['doi']}\nАвторы: {', '.join(rec['creators'])}\n"
                    f"Дата: {rec['publication_date']}\nЛицензия: {rec['license']}\nURL: {rec['url']}\n\n"
                    f"{rec['description'][:5000]}\n\nФайлы:\n" + "\n".join(
                        f"• {f['key']} ({f['size']} байт)" for f in rec['files']))

    def download_zenodo_file(self):
        key = self._selected_zenodo
        if not key or key not in self._zenodo_records:
            QMessageBox.information(self, "Zenodo", "Сначала выберите запись в результатах поиска."); return
        rec = self._zenodo_records[key]
        if not rec['files']:
            QMessageBox.information(self, "Zenodo", "В записи нет доступных файлов."); return
        options = [f["key"] for f in rec['files']]
        from PySide6.QtWidgets import QInputDialog
        name, ok = QInputDialog.getItem(self, "Файл Zenodo", "Выберите файл:", options, 0, False)
        if not ok: return
        entry = next(f for f in rec['files'] if f['key'] == name)
        root = Path.home() / ".rare_earth_ai_zoo" / "downloads"; root.mkdir(parents=True, exist_ok=True)
        dest = root / Path(name).name
        try:
            ZenodoClient().download(entry['download'], str(dest))
            catalog = self._catalog()
            catalog.add_file(dest, source="Zenodo", title=rec['title'], doi=rec['doi'], license=rec['license'], url=rec['url'])
            self.refresh_catalog()
            QMessageBox.information(self, "Загрузка завершена", f"Файл сохранён:\n{dest}")
        except Exception as exc: QMessageBox.critical(self, "Ошибка загрузки", str(exc))

    def import_scientific_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Импорт научных файлов", "",
            "Научные данные (*.csv *.tsv *.xlsx *.xls *.json *.parquet *.xyz *.extxyz *.cif);;Все файлы (*)")
        if not paths: return
        catalog = self._catalog(); messages = []
        for raw in paths:
            p = Path(raw)
            try:
                if p.suffix.lower() in TABLE_EXTS:
                    frame = import_table(p); detail = f"Таблица: {len(frame)} строк × {len(frame.columns)} столбцов"
                elif p.suffix.lower() in STRUCT_EXTS:
                    info = inspect_structure(p); detail = f"Структура: {info.get('atom_count')} атомов"
                else: continue
                catalog.add_file(p, source="local import", notes=detail); messages.append(f"{p.name}: {detail}")
            except Exception as exc: messages.append(f"{p.name}: ОШИБКА — {exc}")
        self.catalog_details.setPlainText("\n".join(messages)); self.refresh_catalog()

    def import_scientific_archive(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выберите архив", "", "Архивы (*.zip *.tar *.tar.gz *.tgz)")
        if not path: return
        dest = Path.home() / ".rare_earth_ai_zoo" / "imports" / Path(path).stem
        try:
            extracted = safe_extract(path, dest); catalog = self._catalog(); added = 0
            for p in extracted:
                if p.suffix.lower() in TABLE_EXTS | STRUCT_EXTS:
                    catalog.add_file(p, source="archive import", title=p.name, notes=f"Из архива {Path(path).name}"); added += 1
            self.refresh_catalog()
            self.catalog_details.setPlainText(f"Распаковано файлов: {len(extracted)}\nДобавлено поддерживаемых файлов в каталог: {added}\nПапка: {dest}")
        except Exception as exc: QMessageBox.critical(self, "Ошибка архива", str(exc))

    def refresh_catalog(self):
        try:
            records = self._catalog().list_records()
            self.catalog_results.clear(); self._zenodo_records = {}
            for i, rec in enumerate(records):
                key = "local:" + str(i); self._zenodo_records[key] = rec
                item = QListWidgetItem(f"[ЛОКАЛЬНО] {rec['title']} | {rec['format']} | {rec['source']}")
                item.setData(Qt.ItemDataRole.UserRole, key); self.catalog_results.addItem(item)
            self.catalog_details.setPlainText(f"Локальных записей в каталоге: {len(records)}")
        except Exception as exc: self.catalog_details.setPlainText(str(exc))

    def load_adsmt_metadata(self):
        self.adsmt_meta_btn.setEnabled(False)
        try:
            rec = self.adsmt_manager.metadata()
            self.adsmt_info.setPlainText(f"{rec['title']}\nDOI: {rec['doi']}\nЛицензия: {rec['license']}\n"
                f"Авторы: {', '.join(rec['creators'])}\nURL: {rec['url']}\n\n" +
                "\n".join(f"{f['key']} — {f['size']/1024/1024:.1f} МБ" for f in rec['files']) +
                "\n\n" + rec['description'][:3000])
        except Exception as exc: QMessageBox.critical(self, "AdsMT / Zenodo", str(exc))
        finally: self.adsmt_meta_btn.setEnabled(True)

    def download_adsmt_dataset(self):
        if hasattr(self, "adsmt_download_thread") and self.adsmt_download_thread.isRunning():
            return
        self.adsmt_meta_btn.setEnabled(False)
        self.adsmt_download_btn.setEnabled(False)
        self.adsmt_info.append("\nЗагрузка и распаковка выбранного набора AdsMT…")
        self.adsmt_download_thread = AdsMTDownloadThread(
            self.adsmt_manager, self.adsmt_dataset.currentText()
        )
        self.adsmt_download_thread.completed.connect(self._adsmt_dataset_downloaded)
        self.adsmt_download_thread.failed.connect(self._adsmt_dataset_download_failed)
        self.adsmt_download_thread.start()

    def _adsmt_dataset_downloaded(self, result):
        try:
            rec = result['record']
            catalog = self._catalog()
            catalog.add_file(
                result['archive'], source="Zenodo / AdsMT", title=rec['title'], doi=rec['doi'],
                license=rec['license'], url=rec['url'],
                notes="Архив датасета AdsMT; распакован в " + result['directory'],
            )
            for raw in result['files']:
                p = Path(raw)
                # Preserve provenance for every extracted asset, including LMDB and binary graph data.
                catalog.add_file(
                    p, source="Zenodo / AdsMT", title=p.name, doi=rec['doi'],
                    license=rec['license'], url=rec['url'],
                    notes="Распакованный файл AdsMT; тип будет определён специализированным адаптером",
                )
            self.refresh_catalog()
            QMessageBox.information(
                self, "AdsMT загружен",
                f"Архив: {result['archive']}\nФайлов распаковано: {len(result['files'])}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка регистрации AdsMT", f"{type(exc).__name__}: {exc}")
        finally:
            self.adsmt_meta_btn.setEnabled(True)
            self.adsmt_download_btn.setEnabled(True)

    def _adsmt_dataset_download_failed(self, message):
        self.adsmt_meta_btn.setEnabled(True)
        self.adsmt_download_btn.setEnabled(True)
        QMessageBox.critical(self, "Ошибка AdsMT", message)

    def load_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите датасет", "",
            "Таблицы (*.csv *.tsv *.xlsx *.xls *.json *.parquet)"
        )
        if not path:
            return
        try:
            frame = import_table(path)
            self._set_dataframe(frame, Path(path).name)
        except Exception as exc:
            import traceback
            details = traceback.format_exc()
            log_path = Path(__file__).resolve().parents[2] / "startup_error.log"
            log_path.write_text(details, encoding="utf-8")
            QMessageBox.critical(
                self, "Не удалось загрузить датасет",
                f"{type(exc).__name__}: {exc}\n\nПодробности записаны в файле startup_error.log в папке проекта"
            )

    def load_demo(self):
        """Load a clearly labelled synthetic table for the 2D gas-adsorption task."""
        demo_path = Path(__file__).resolve().parents[2] / "data" / "DEMO_SYNTHETIC_2D_GAS_ADSORPTION.csv"
        if not demo_path.is_file():
            QMessageBox.warning(
                self, "Демо-данные не найдены",
                f"Не найден файл демонстрационного набора:\n{demo_path}"
            )
            return
        try:
            frame = pd.read_csv(demo_path)
            self._set_dataframe(frame, demo_path.name)
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка демо-данных", f"{type(exc).__name__}: {exc}")

    def _set_dataframe(self, df, name):
        if df.empty: raise ValueError("Файл не содержит строк.")
        self.df = df
        report = analyze_dataset(df)
        self.file_label.setText(name)
        summary = (
            f"Строк: {report.n_rows} | Столбцов: {report.n_cols} | Пропусков: {report.missing_total} | "
            f"Дубликатов: {report.duplicates} | Константных столбцов: {len(report.constant_cols)}"
        )
        if "DEMO_SYNTHETIC" in str(name).upper():
            summary += "\nВНИМАНИЕ: синтетические демонстрационные значения, НЕ DFT и НЕ экспериментальные данные."
        self.data_summary.setText(summary)
        preview = df.head(100)
        self.data_table.setRowCount(len(preview)); self.data_table.setColumnCount(len(preview.columns))
        self.data_table.setHorizontalHeaderLabels([str(c) for c in preview.columns])
        for i, (_, row) in enumerate(preview.iterrows()):
            for j, value in enumerate(row):
                self.data_table.setItem(i, j, QTableWidgetItem(str(value)))
        self.target_combo.clear()
        self.target_combo.addItems([str(c) for c in df.columns])
        self._refresh_models()
        self.statusBar().showMessage(f"Загружен набор: {name}")

    def _refresh_models(self):
        self.model_list.clear()
        if self.df is None: return
        target = self.target_combo.currentText()
        task = self.task_combo.currentData()
        if not target: return
        if task == "auto": task = infer_task(self.df, target)
        for key, (name, group) in available_models(task).items():
            item = QListWidgetItem(f"{name}  [{group}]")
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            item.setCheckState(Qt.CheckState.Checked)
            self.model_list.addItem(item)

    def select_all_models(self):
        for i in range(self.model_list.count()): self.model_list.item(i).setCheckState(Qt.CheckState.Checked)

    def prepare_task(self):
        if self.df is None:
            QMessageBox.warning(self, "Нет данных", "Сначала загрузите датасет."); return
        target = self.target_combo.currentText()
        task = self.task_combo.currentData()
        if task == "auto": task = infer_task(self.df, target)
        keys = [self.model_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.model_list.count()) if self.model_list.item(i).checkState() == Qt.CheckState.Checked]
        if not keys:
            QMessageBox.warning(self, "Нет моделей", "Выберите хотя бы одну модель."); return
        try:
            self.prepared = prepare_data(self.df, target, task, self.test_size.currentData(), self.imbalance.isChecked())
            self.selected_keys = keys; self.task = task
            self.train_info.setText(f"Задача: {task} | target: {target} | моделей: {len(keys)} | "
                                    f"train: {len(self.prepared['y_train'])} | test: {len(self.prepared['y_test'])}")
            self.tabs.setCurrentIndex(2)
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка подготовки", str(exc))

    def start_training(self):
        if self.prepared is None:
            QMessageBox.information(self, "Нет задачи", "Сначала подготовьте задачу."); return
        self.train_button.setEnabled(False); self.progress.setValue(0)
        self.progress.setMaximum(len(self.selected_keys))
        self.progress_label.setText("Модели обучаются параллельно…")
        self.thread = TrainingThread(self.prepared, self.task, self.selected_keys)
        self.thread.progress.connect(self.on_progress)
        self.thread.completed.connect(self.on_training_done)
        self.thread.failed.connect(self.on_training_failed)
        self.thread.start()

    def on_progress(self, done, total, key):
        self.progress.setMaximum(total); self.progress.setValue(done)
        self.progress_label.setText(f"Завершено {done}/{total}: {key}")

    def on_training_done(self, results, errors, winner_metric):
        self.train_button.setEnabled(True)
        self.results, self.errors = results, errors
        self.winner, self.selection_metric = winner_metric
        self._show_results()
        self.tabs.setCurrentIndex(3)
        self.statusBar().showMessage("Обучение завершено")

    def on_training_failed(self, message):
        self.train_button.setEnabled(True)
        QMessageBox.critical(self, "Ошибка обучения", message)

    def _show_results(self):
        keys = list(self.results)
        metric_names = sorted({m for r in self.results.values() for m in r["metrics"]})
        self.results_table.setRowCount(len(keys)); self.results_table.setColumnCount(2+len(metric_names))
        self.results_table.setHorizontalHeaderLabels(["Модель", "Статус"] + metric_names)
        for i, key in enumerate(keys):
            self.results_table.setItem(i, 0, QTableWidgetItem(key))
            self.results_table.setItem(i, 1, QTableWidgetItem("ПОБЕДИТЕЛЬ" if key == self.winner else "Готово"))
            for j, metric in enumerate(metric_names, 2):
                value = self.results[key]["metrics"].get(metric)
                self.results_table.setItem(i, j, QTableWidgetItem("" if value is None else f"{value:.5g}"))
        lines = [f"Лучшая модель: {self.winner or 'нет'}", f"Критерий выбора: {self.selection_metric or '—'}", ""]
        for key, result in sorted(self.results.items(), key=lambda x: x[1]["primary_value"]):
            lines.append(f"{key}: " + " | ".join(f"{k}={v:.5g}" for k, v in result["metrics"].items()))
            if result["importance"]:
                lines.append("  Важные признаки: " + ", ".join(result["importance"].keys()))
        if self.errors:
            lines += ["", "Ошибки:"] + [f"{k}: {v}" for k, v in self.errors.items()]
        html = "<pre>" + "\\n".join(lines) + "</pre>"
        if self.winner and self.winner in self.results:
            import html as html_module
            encoded = self.results[self.winner].get("diagnostic_png", "")
            if encoded:
                html += f'<h3>Диагностика победителя: {html_module.escape(self.winner)}</h3><img src="data:image/png;base64,{encoded}" width="520">'
        self.results_text.setHtml(html)

    def save_results(self):
        if not self.results:
            QMessageBox.information(self, "Нет результатов", "Сначала обучите модели."); return
        folder = QFileDialog.getExistingDirectory(self, "Папка для сохранения", str(Path.home()))
        if not folder: return
        try:
            self.experiment_dir = save_experiment(folder, self.prepared, self.results, self.errors, self.winner, self.selection_metric)
            QMessageBox.information(self, "Сохранено", f"Эксперимент сохранён:\n{self.experiment_dir}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка сохранения", str(exc))

    def closeEvent(self, event):
        if hasattr(self, "adsmt_repo_path"):
            repo_path = self.adsmt_repo_path.text().strip()
            if repo_path:
                settings = self._load_adsmt_settings_dict()
                settings["adsmt_repo_path"] = repo_path
                if hasattr(self, "adsmt_distro"):
                    distro = self.adsmt_distro.text().strip()
                    if distro:
                        settings["adsmt_distro"] = distro
                if hasattr(self, "adsmt_conda_env"):
                    env_name = self.adsmt_conda_env.text().strip()
                    if env_name:
                        settings["adsmt_conda_env"] = env_name
                try:
                    save_app_settings(settings)
                except OSError:
                    pass
        super().closeEvent(event)

def run():
    import sys
    import traceback
    from pathlib import Path

    def log_exception(exc_type, exc_value, exc_tb):
        details = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        log_path = Path(__file__).resolve().parents[2] / "startup_error.log"
        try:
            log_path.write_text(details, encoding="utf-8")
        finally:
            sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = log_exception
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    app.setStyle("Fusion")
    try:
        window = MainWindow()
        window.show()
    except Exception:
        details = traceback.format_exc()
        log_path = Path(__file__).resolve().parents[2] / "startup_error.log"
        log_path.write_text(details, encoding="utf-8")
        raise
    return app.exec()
