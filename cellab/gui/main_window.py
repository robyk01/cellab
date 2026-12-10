from __future__ import annotations
import random
import sys
import threading
import time
import unittest
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QMainWindow, QPlainTextEdit, QPushButton, QScrollArea, QSlider, QSpinBox,
    QVBoxLayout, QWidget,
)
from PySide6.QtGui import QGuiApplication

from cellab.core.analysis import SimulationAnalyzer
from cellab.core.automaton import CellularAutomaton
from cellab.core.grid import BoundaryMode
from cellab.core.presets import create_automaton, list_presets, load_preset
from cellab.core.storage import StorageManager
from cellab import nlp
from .grid_view import GridView
from .spinner import Spinner

try:
    from cellab.ml.predictor import NeuralPredictor
    TORCH_ERROR = ""
except ImportError as _error:  # PyTorch optional when running symbolic-only mode
    NeuralPredictor = None  # type: ignore[assignment]
    TORCH_ERROR = str(_error)

GRID_SIZE = 40  # default size of the square grid on screen
GRID_SIZES = (16, 24, 32, 40, 64, 100)  # choices in the "Grid size" box above the grid
CNN_TRAIN_SIZE = 16  # FateCNN was trained on 16x16 episodes (data/<game>/)
MAX_HISTORY = 200  # keep memory bounded while the simulation runs for a long time
MAX_TRACKED_STATES = 20_000  # cycle detection remembers up to this many grids (~32 MB for 40x40)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"  # written by generate_dataset.py (Deliverable 3)
SPLIT_NAMES = ("train", "val", "test")


@dataclass
class GameInfo:
    key: str
    factory: Callable[..., CellularAutomaton]
    state_names: List[str]
    colors: Dict[int, str]
    random_density: float  # share of cells set to state 1 by "Random"


DEFAULT_GAME = "Conway's Game of Life"

# Display-only settings (the rules themselves are in cellab/rules/*.json).
# A rule file not listed here still works: it gets the default palette and density.
DISPLAY: Dict[str, tuple] = {
    "game_of_life": ({0: "#1b1c23", 1: "#7cd992"}, 0.30),
    "brians_brain": ({0: "#1b1c23", 1: "#f2f3f7", 2: "#4f8cff"}, 0.12),
    "seeds": ({0: "#1b1c23", 1: "#f4a259"}, 0.05),
}
PALETTE = ["#1b1c23", "#7cd992", "#4f8cff", "#f4a259", "#f2f3f7", "#c77dff", "#ff6b6b"]
DEFAULT_DENSITY = 0.2


def default_colors(num_states: int) -> Dict[int, str]:
    return {s: PALETTE[s % len(PALETTE)] for s in range(num_states)}


def load_games() -> Dict[str, GameInfo]:
    """One entry per JSON rule file in cellab/rules/, keyed by the game's display name."""
    games: Dict[str, GameInfo] = {}
    for preset in list_presets():
        colors, density = DISPLAY.get(preset.key, (default_colors(preset.num_states), DEFAULT_DENSITY))
        games[preset.name] = GameInfo(
            preset.key, partial(create_automaton, preset), preset.state_names, colors, density
        )
    return games


GAMES: Dict[str, GameInfo] = load_games()


def _short_name(test: unittest.TestCase) -> str:
    return test.id().rsplit(".", 1)[-1].removeprefix("test_")


class _RecordingResult(unittest.TestResult):
    """Collects one short line per test, e.g. '✔ seeds_automaton'."""

    def __init__(self):
        super().__init__()
        self.lines: List[str] = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.lines.append(f"✔ {_short_name(test)}")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.lines.append(f"✘ {_short_name(test)}  (failed)")

    def addError(self, test, err):
        super().addError(test, err)
        self.lines.append(f"✘ {_short_name(test)}  (error)")


def section_label(text: str) -> QLabel:
    label = QLabel(text.upper())
    label.setObjectName("section")
    return label


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CelLab")
        # Open at a comfortable size that still fits small / high-scaling screens
        screen = QGuiApplication.primaryScreen().availableGeometry()
        self.resize(min(1180, int(screen.width() * 0.9)), min(800, int(screen.height() * 0.9)))

        self.ca: CellularAutomaton
        self.game: GameInfo
        self.generation = 0
        self.paint_state = 1
        self.grid_size = GRID_SIZE  # size used by game changes, Random and the size box
        # Cycle detection: grid state -> first generation it was seen at
        self.seen_states: Dict[bytes, int] = {}
        self.cycle_found = False
        # Dataset viewer (Deliverable 3): the opened dataset and the episode on screen
        self.dataset: Optional[dict] = None
        self.dataset_folder: Optional[Path] = None
        self.dataset_preset = None
        self.episode: Optional[int] = None  # None = the grid is not a dataset episode
        # Questions panel: the question running in a background thread (None = idle)
        self._qa_job: Optional[dict] = None
        self.predictor = NeuralPredictor(PROJECT_ROOT / "checkpoints") if NeuralPredictor is not None else None

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.step)

        self._build_ui()
        self.load_game(self.game_combo.currentText())

    # ---- layout ---------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget(objectName="central")
        root = QHBoxLayout(central)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(18)
        self.setCentralWidget(central)

        # Left: grid card
        grid_card = QFrame(objectName="gridCard")
        grid_layout = QVBoxLayout(grid_card)
        grid_layout.setContentsMargins(14, 14, 14, 12)
        size_row = QHBoxLayout()
        size_row.setSpacing(8)
        size_row.addWidget(QLabel("Grid size", objectName="message"))
        self.size_combo = QComboBox()
        for n in GRID_SIZES:
            label = f"{n} × {n}" + ("  (CNN training size)" if n == CNN_TRAIN_SIZE else "")
            self.size_combo.addItem(label, (n, n))
        self.size_combo.setCurrentIndex(GRID_SIZES.index(GRID_SIZE))
        self.size_combo.currentIndexChanged.connect(self._on_size_changed)
        size_row.addWidget(self.size_combo)
        size_row.addStretch(1)
        grid_layout.addLayout(size_row)
        self.grid_view = GridView()
        self.grid_view.cell_pressed.connect(self.on_cell_pressed)
        self.grid_view.cell_dragged.connect(self.on_cell_dragged)
        self.status_label = QLabel(objectName="status")
        self.cycle_label = QLabel(objectName="cycle")
        self.cycle_label.setWordWrap(True)
        self.cycle_label.hide()
        grid_layout.addWidget(self.grid_view, 1)
        grid_layout.addWidget(self.status_label)
        grid_layout.addWidget(self.cycle_label)
        root.addWidget(grid_card, 1)

        # Right: control panel. It scrolls when the window is too short to show everything.
        panel = QFrame(objectName="panel")
        panel.setFixedWidth(460)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(1, 1, 1, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setAutoFillBackground(False)
        content = QWidget(objectName="panelContent")
        side = QVBoxLayout(content)
        side.setContentsMargins(17, 17, 17, 17)
        side.setSpacing(8)
        scroll.setWidget(content)
        panel_layout.addWidget(scroll)
        root.addWidget(panel)

        title = QLabel("CelLab", objectName="title")
        subtitle = QLabel("Cellular automata simulator", objectName="subtitle")
        side.addWidget(title)
        side.addWidget(subtitle)
        side.addSpacing(10)

        # Game selection
        side.addWidget(section_label("Game"))
        self.game_combo = QComboBox()
        self.game_combo.addItems(GAMES.keys())
        if DEFAULT_GAME in GAMES:
            self.game_combo.setCurrentText(DEFAULT_GAME)
        self.game_combo.currentTextChanged.connect(self.load_game)
        side.addWidget(self.game_combo)
        self.legend = QLabel(objectName="message")
        self.legend.setTextFormat(Qt.TextFormat.RichText)
        side.addWidget(self.legend)
        side.addSpacing(8)

        # Simulation controls
        side.addWidget(section_label("Simulation"))
        controls = QGridLayout()
        controls.setSpacing(8)
        self.play_button = QPushButton("▶  Play", objectName="primary")
        self.play_button.clicked.connect(self.toggle_play)
        step_button = QPushButton("Step")
        step_button.clicked.connect(self.step)
        random_button = QPushButton("Random")
        random_button.clicked.connect(self.randomize)
        clear_button = QPushButton("Clear")
        clear_button.clicked.connect(self.clear)
        controls.addWidget(self.play_button, 0, 0, 1, 3)
        controls.addWidget(step_button, 1, 0)
        controls.addWidget(random_button, 1, 1)
        controls.addWidget(clear_button, 1, 2)
        side.addLayout(controls)

        # Save / load (uses cellab.core.storage)
        storage_row = QHBoxLayout()
        storage_row.setSpacing(8)
        save_button = QPushButton("Save")
        save_button.clicked.connect(self.save_dialog)
        load_button = QPushButton("Load")
        load_button.clicked.connect(self.load_dialog)
        storage_row.addWidget(save_button)
        storage_row.addWidget(load_button)
        side.addLayout(storage_row)
        self.storage_message = QLabel(objectName="message")
        self.storage_message.setWordWrap(True)
        self.storage_message.hide()
        side.addWidget(self.storage_message)

        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel("Speed", objectName="message"))
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(1, 30)  # steps per second
        self.speed_slider.setValue(10)
        self.speed_slider.valueChanged.connect(self._update_speed)
        speed_row.addWidget(self.speed_slider, 1)
        side.addLayout(speed_row)
        side.addSpacing(8)

        # Dataset viewer (Deliverable 3, files from generate_dataset.py)
        side.addWidget(section_label("Dataset"))
        open_dataset_button = QPushButton("Open dataset…")
        open_dataset_button.clicked.connect(self.open_dataset_dialog)
        side.addWidget(open_dataset_button)
        episode_row = QHBoxLayout()
        episode_row.setSpacing(8)
        self.prev_episode_button = QPushButton("◀")
        self.prev_episode_button.clicked.connect(lambda: self.episode_spin.stepBy(-1))
        self.episode_spin = QSpinBox()
        # The arrows are hidden in style.py (NoButtons breaks the layout of a styled QSpinBox)
        self.episode_spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.episode_spin.setPrefix("Episode ")
        self.episode_spin.setKeyboardTracking(False)  # load once the number is typed in
        self.episode_spin.valueChanged.connect(self.load_episode)
        self.next_episode_button = QPushButton("▶")
        self.next_episode_button.clicked.connect(lambda: self.episode_spin.stepBy(1))
        self.random_episode_button = QPushButton("Random")
        self.random_episode_button.clicked.connect(self.random_episode)
        episode_row.addWidget(self.prev_episode_button)
        episode_row.addWidget(self.episode_spin, 1)
        episode_row.addWidget(self.next_episode_button)
        episode_row.addWidget(self.random_episode_button)
        side.addLayout(episode_row)
        self.dataset_message = QLabel(
            "Open a dataset.npz from data/&lt;game&gt;/ (made by generate_dataset.py), "
            "then Play or Step through an episode.", objectName="message",
        )
        self.dataset_message.setWordWrap(True)
        self.dataset_message.setTextFormat(Qt.TextFormat.RichText)
        side.addWidget(self.dataset_message)
        self._set_episode_controls_enabled(False)
        side.addSpacing(8)

        # Questions Q1–Q5 (exact SimulationAnalyzer for any N)
        side.addWidget(section_label("Questions (Exact, any N)"))
        self.qa_combo = QComboBox()
        self.qa_combo.addItems([
            "Q1: State after N steps",
            "Q2: Reaches stable state? (<= N)",
            "Q3: Pattern occurs? (<= N)",
            "Q4: Cell counts after N steps",
            "Q5: Enters a cycle? (<= N)",
        ])
        self.qa_combo.currentIndexChanged.connect(self._on_qa_changed)
        side.addWidget(self.qa_combo)

        qa_row = QHBoxLayout()
        qa_row.setSpacing(8)
        self.qa_n_spin = QSpinBox()
        self.qa_n_spin.setRange(1, 500)
        self.qa_n_spin.setValue(100)
        self.qa_n_spin.setPrefix("N = ")
        # The style sheet padding does not reach the text box inside a QSpinBox
        self.qa_n_spin.lineEdit().setTextMargins(10, 0, 10, 0)
        self.ask_button = QPushButton("Ask", objectName="primary")
        self.ask_button.clicked.connect(self.run_question_query)
        qa_row.addWidget(self.qa_n_spin, 1)
        qa_row.addWidget(self.ask_button)
        side.addLayout(qa_row)

        # Shown while a question runs (large N can take a few seconds)
        busy_row = QHBoxLayout()
        busy_row.setSpacing(8)
        self.qa_spinner = Spinner()
        self.qa_busy_label = QLabel(objectName="message")
        self.qa_busy_label.hide()
        busy_row.addWidget(self.qa_spinner)
        busy_row.addWidget(self.qa_busy_label, 1)
        side.addLayout(busy_row)
        self.qa_poll_timer = QTimer(self)
        self.qa_poll_timer.setInterval(100)
        self.qa_poll_timer.timeout.connect(self._poll_question)

        self.qa_pattern_input = QPlainTextEdit()
        self.qa_pattern_input.setPlainText("1 1 1")
        self.qa_pattern_input.setPlaceholderText("Pattern rows (use . for wildcard), e.g.\n1 1 1")
        self.qa_pattern_input.setFixedHeight(75)
        self.qa_pattern_input.hide()
        side.addWidget(self.qa_pattern_input)

        self.qa_output = QPlainTextEdit(objectName="qaOutput")
        self.qa_output.setReadOnly(True)
        self.qa_output.setPlaceholderText("Ask any of Q1–Q5 for N = 1..500.")
        self.qa_output.setFixedHeight(105)
        side.addWidget(self.qa_output)
        side.addSpacing(8)

        # Neural Network (Deliverable 3 — direct question prediction without simulation)
        side.addWidget(section_label("Neural Predictor (FateCNN)"))
        nn_btn_row = QHBoxLayout()
        nn_btn_row.setSpacing(8)
        self.predict_fate_button = QPushButton("Predict Q2/Q4/Q5", objectName="primary")
        self.predict_fate_button.clicked.connect(self.predict_fate_nn)
        verify_button = QPushButton("Verify Exact (25)")
        verify_button.clicked.connect(self.verify_exact_25)
        nn_btn_row.addWidget(self.predict_fate_button)
        nn_btn_row.addWidget(verify_button)
        side.addLayout(nn_btn_row)

        self.nn_output = QPlainTextEdit(objectName="nnOutput")
        self.nn_output.setReadOnly(True)
        self.nn_output.setPlaceholderText("Predict Q2 (stability), Q4 (counts), Q5 (cycle) from current grid without simulating.")
        self.nn_output.setFixedHeight(155)
        side.addWidget(self.nn_output)
        side.addSpacing(8)

        # Tests
        side.addWidget(section_label("Tests"))
        tests_button = QPushButton("Run tests")
        tests_button.clicked.connect(self.run_tests)
        side.addWidget(tests_button)
        self.test_summary = QLabel("Not run yet", objectName="message")
        side.addWidget(self.test_summary)
        self.test_output = QPlainTextEdit(objectName="testOutput")
        self.test_output.setReadOnly(True)
        self.test_output.setPlaceholderText("Test results appear here")
        self.test_output.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.test_output.setFixedHeight(155)
        side.addWidget(self.test_output)
        side.addSpacing(10)

        # Natural language rules (for the L13 NLP deliverable)
        side.addWidget(section_label("Rules in natural language"))
        self.nl_input = QPlainTextEdit()
        self.nl_input.setPlaceholderText(
            "e.g. A dead cell with exactly 3 live neighbors becomes alive."
        )
        self.nl_input.setFixedHeight(80)
        side.addWidget(self.nl_input)
        convert_button = QPushButton("Convert to rules")
        convert_button.clicked.connect(self.convert_rules)
        side.addWidget(convert_button)
        self.nl_message = QLabel(objectName="message")
        self.nl_message.setWordWrap(True)
        side.addWidget(self.nl_message)
        side.addStretch(1)  # extra height goes below the controls, not into them

        self._update_speed()

    # ---- simulation -----------------------------------------------------

    def load_game(self, name: str) -> None:
        self.stop()
        self.game = GAMES[name]
        self.ca = self.game.factory(width=self.grid_size, height=self.grid_size)
        self._update_legend()
        self.nl_message.clear()
        self.nn_output.clear()
        self.qa_output.clear()
        self._update_nn_controls()  # after clearing, so a "PyTorch missing" note stays visible
        self.randomize()

    def _update_legend(self) -> None:
        self.legend.setText("   ".join(
            f'<span style="color:{self.game.colors[s] if s else "#5a5c68"}">■</span> {n}'
            for s, n in enumerate(self.game.state_names)
        ))

    def randomize(self) -> None:
        density = self.game.random_density
        matrix = [
            [1 if random.random() < density else 0 for _ in range(self.ca.width)]
            for _ in range(self.ca.height)
        ]
        self.ca.set_grid(matrix)
        self.generation = 0
        self.reset_cycle_tracking()
        self.refresh()

    def clear(self) -> None:
        self.ca.set_grid([[0] * self.ca.width for _ in range(self.ca.height)])
        self.generation = 0
        self.reset_cycle_tracking()
        self.refresh()

    def step(self) -> None:
        self.ca.step()
        del self.ca.history[:-MAX_HISTORY]
        self.generation += 1
        self.check_for_cycle()
        self.refresh()

    # ---- grid size ------------------------------------------------------

    def _on_size_changed(self, index: int) -> None:
        """New square grid of the chosen size, same game, random start (like Random)."""
        width, height = self.size_combo.itemData(index)
        if (width, height) == (self.ca.width, self.ca.height):
            return
        self.stop()
        self.grid_size = width
        self.ca = CellularAutomaton(
            width=width,
            height=height,
            num_states=self.ca.num_states,
            rules=list(self.ca.rules),
            boundary_mode=self.ca.boundary_mode,
            neighborhood=self.ca.neighborhood,
            name=self.ca.name,
            experiment_params=dict(self.ca.experiment_params),
        )
        self.nn_output.clear()
        self.qa_output.clear()
        self._update_nn_controls()
        self.randomize()

    def _sync_size_combo(self) -> None:
        """Shows the size of a grid loaded from a file or dataset (adds it to the list if new)."""
        size = (self.ca.width, self.ca.height)
        index = self.size_combo.findData(size)
        if index < 0:
            self.size_combo.addItem(f"{size[0]} × {size[1]}", size)
            index = self.size_combo.count() - 1
        self.size_combo.blockSignals(True)  # don't replace the loaded grid with a random one
        self.size_combo.setCurrentIndex(index)
        self.size_combo.blockSignals(False)
        if size[0] == size[1]:
            self.grid_size = size[0]

    # ---- cycle detection ------------------------------------------------

    def _state_key(self) -> bytes:
        """The whole grid packed into bytes, so states can be compared quickly."""
        return bytes(state for row in self.ca.grid.cells for state in row)

    def reset_cycle_tracking(self) -> None:
        """Start watching for cycles from the current grid (after any manual change)."""
        self.seen_states = {self._state_key(): self.generation}
        self.cycle_found = False
        self.cycle_label.hide()
        # A changed grid is no longer the dataset episode (load_episode sets it again)
        if self.episode is not None:
            self._show_dataset_message(
                f"The grid was changed, so it is no longer episode {self.episode}. "
                "Pick an episode to load it again."
            )
        self.episode = None

    def check_for_cycle(self) -> None:
        """Called after every step: has the grid been in this exact state before?"""
        if self.cycle_found:
            return
        key = self._state_key()
        if key in self.seen_states:
            start = self.seen_states[key]
            length = self.generation - start
            self.cycle_found = True
            if length == 1:
                text = f"Stable since generation {start}: the grid no longer changes."
            else:
                text = (
                    f"Cycle found at generation {self.generation}: the grid is back to "
                    f"generation {start} and repeats every {length} generations."
                )
            self.cycle_label.setText(text)
            self.cycle_label.show()
        elif len(self.seen_states) < MAX_TRACKED_STATES:
            self.seen_states[key] = self.generation

    def toggle_play(self) -> None:
        if self.timer.isActive():
            self.stop()
        else:
            self.timer.start()
            self.play_button.setText("❚❚  Pause")

    def stop(self) -> None:
        self.timer.stop()
        if hasattr(self, "play_button"):
            self.play_button.setText("▶  Play")

    def _update_speed(self) -> None:
        self.timer.setInterval(int(1000 / self.speed_slider.value()))

    def refresh(self) -> None:
        self.grid_view.set_grid(self.ca.grid, self.game.colors)
        counts = "   ·   ".join(
            f"{name}: {self.ca.grid.count_cells_of_type(state)}"
            for state, name in enumerate(self.game.state_names)
        )
        self.status_label.setText(f"Generation {self.generation}   ·   {counts}")
        if self.episode is not None:
            self._update_episode_message()

    # ---- dataset viewer (Deliverable 3) ---------------------------------

    def open_dataset_dialog(self) -> None:
        self.stop()
        start = DATA_DIR if DATA_DIR.is_dir() else PROJECT_ROOT
        # Pick the dataset.npz file itself: a folder picker shows the data/ folders empty
        path, _ = QFileDialog.getOpenFileName(
            self, "Open dataset (data/<automaton>/dataset.npz)", str(start), "Dataset (*.npz)"
        )
        if path:
            self.open_dataset(str(Path(path).parent))

    def open_dataset(self, folder: str) -> None:
        try:
            from cellab.dataset import load_dataset  # needs NumPy (requirements-ml.txt)
        except ImportError:
            self._show_dataset_message("NumPy is not installed: pip install -r requirements-ml.txt", error=True)
            return
        folder_path = Path(folder)
        if not (folder_path / "dataset.npz").is_file():
            self._show_dataset_message(
                f"{folder_path.name} has no dataset.npz. Pick data/game_of_life/dataset.npz, for example.", error=True
            )
            return
        try:
            dataset = load_dataset(folder_path)
            preset = load_preset(dataset["metadata"]["automaton"])
        except Exception as error:  # bad files, unknown automaton, ...
            self._show_dataset_message(f"Could not open {folder_path.name}: {error}", error=True)
            return

        self.dataset, self.dataset_folder = dataset, folder_path
        self.dataset_preset = preset
        num_episodes = dataset["metadata"]["num_episodes"]
        self.episode_spin.blockSignals(True)
        self.episode_spin.setRange(0, num_episodes - 1)
        self.episode_spin.setValue(0)
        self.episode_spin.blockSignals(False)
        self._set_episode_controls_enabled(True)
        self.load_episode(0)

    def random_episode(self) -> None:
        if self.dataset is None:
            return
        index = random.randrange(self.episode_spin.maximum() + 1)
        if index == self.episode_spin.value():
            self.load_episode(index)  # valueChanged would not fire for the same number
        else:
            self.episode_spin.setValue(index)

    def load_episode(self, index: int) -> None:
        """Puts G_0 of the episode on the grid. Play / Step then simulate it with the engine."""
        if self.dataset is None:
            return
        self.stop()
        meta, arrays = self.dataset["metadata"], self.dataset["arrays"]
        preset = self.dataset_preset

        self.ca = create_automaton(
            preset, width=meta["width"], height=meta["height"],
            initial_matrix=arrays["grids"][index, 0].tolist(),
            boundary_mode=BoundaryMode(meta["boundary_mode"]),
        )
        if preset.name in GAMES:
            self.game = GAMES[preset.name]
            self.game_combo.blockSignals(True)  # don't replace the episode with a random grid
            self.game_combo.setCurrentText(preset.name)
            self.game_combo.blockSignals(False)
        else:
            self.game = self._generic_game(preset.num_states)
        self._update_legend()
        self._sync_size_combo()
        self._update_nn_controls()
        self.generation = 0
        self.reset_cycle_tracking()
        self.episode = index
        self.episode_spin.blockSignals(True)  # keep the box in sync when called directly
        self.episode_spin.setValue(index)
        self.episode_spin.blockSignals(False)
        self.refresh()

    def _update_episode_message(self) -> None:
        """Episode labels, and whether the grid on screen equals the stored generation."""
        meta, arrays = self.dataset["metadata"], self.dataset["arrays"]
        e, t, T = self.episode, self.generation, meta["num_steps"]

        stable = int(arrays["stable_step"][e])
        if arrays["has_cycle"][e]:
            start, length = int(arrays["cycle_start"][e]), int(arrays["cycle_length"][e])
            fate = f"stable from generation {stable}" if length == 1 else \
                f"cycle from generation {start}, period {length}"
        else:
            fate = f"no repeat within {T} steps"
        density = f", density {arrays['init_density'][e]:.2f}" if "init_density" in arrays else ""

        if t <= T:
            same = arrays["grids"][e, t].tolist() == self.ca.grid.cells
            check = ('<span style="color:#7cd992">✔ same as the dataset</span>' if same
                     else '<span style="color:#ff6b6b">✘ differs from the dataset</span>')
            progress = f"Generation {t} of {T}: {check}"
        else:
            progress = f"Generation {t}: past the {T} stored generations"

        self._show_dataset_message(
            f"<b>{self.dataset_folder.name}</b>, episode {e} ({SPLIT_NAMES[int(arrays['split'][e])]}{density})<br>"
            f"Label: {fate}<br>{progress}"
        )

    def _set_episode_controls_enabled(self, enabled: bool) -> None:
        for widget in (self.prev_episode_button, self.episode_spin,
                       self.next_episode_button, self.random_episode_button):
            widget.setEnabled(enabled)

    def _show_dataset_message(self, text: str, error: bool = False) -> None:
        self.dataset_message.setText(f'<span style="color:#ff6b6b">{text}</span>' if error else text)

    # ---- save / load ----------------------------------------------------

    def save_dialog(self) -> None:
        self.stop()
        path, _ = QFileDialog.getSaveFileName(
            self, "Save simulation", str(PROJECT_ROOT / "simulation.json"), "Simulation (*.json)"
        )
        if path:
            self.save_to(path)

    def load_dialog(self) -> None:
        self.stop()
        path, _ = QFileDialog.getOpenFileName(
            self, "Load simulation", str(PROJECT_ROOT), "Simulation (*.json)"
        )
        if path:
            self.load_from(path)

    def save_to(self, path: str) -> None:
        # The window trims history while running, so the generation number is saved
        # separately and history is left out (it would make files very large).
        self.ca.experiment_params["generation"] = self.generation
        try:
            StorageManager.save(self.ca, path, include_history=False)
        except OSError as error:
            self._show_storage_message(f"Could not save: {error}", error=True)
            return
        self._show_storage_message(f"Saved to {Path(path).name}")

    def load_from(self, path: str) -> None:
        try:
            ca = StorageManager.load(path)
        except Exception as error:  # bad JSON, missing fields, invalid states, ...
            self._show_storage_message(f"Could not load {Path(path).name}: {error}", error=True)
            return

        self.ca = ca
        self.generation = ca.experiment_params.get("generation", ca.current_step)
        if ca.name in GAMES:
            self.game = GAMES[ca.name]
            self.game_combo.blockSignals(True)  # don't reset the loaded grid
            self.game_combo.setCurrentText(ca.name)
            self.game_combo.blockSignals(False)
        else:
            self.game = self._generic_game(ca.num_states)
        self._update_legend()
        self._sync_size_combo()
        self._update_nn_controls()
        self.reset_cycle_tracking()
        self.refresh()
        self._show_storage_message(
            f"Loaded {Path(path).name}: {ca.name}, {ca.width}×{ca.height}, generation {self.generation}"
        )

    def _generic_game(self, num_states: int) -> GameInfo:
        """Display settings for a saved automaton that isn't one of the presets."""
        return GameInfo(
            key="custom",
            factory=self.game.factory,
            state_names=[f"State {s}" for s in range(num_states)],
            colors=default_colors(num_states),
            random_density=DEFAULT_DENSITY,
        )

    def _on_qa_changed(self, idx: int) -> None:
        self.qa_pattern_input.setVisible(idx == 2)  # Show pattern editor only for Q3

    @staticmethod
    def _parse_pattern(text: str, num_states: int) -> List[List[Optional[int]]]:
        rows: List[List[Optional[int]]] = []
        for line in text.strip().splitlines():
            tokens = line.strip().split()
            if not tokens:
                continue
            row: List[Optional[int]] = []
            for tok in tokens:
                if tok in (".", "?", "*"):
                    row.append(None)
                else:
                    val = int(tok)
                    if not 0 <= val < num_states:
                        raise ValueError(f"State {val} must be in 0..{num_states - 1}")
                    row.append(val)
            rows.append(row)
        if not rows:
            raise ValueError("Pattern cannot be empty.")
        width = len(rows[0])
        if any(len(r) != width for r in rows):
            raise ValueError("All pattern rows must have the same length.")
        return rows

    def run_question_query(self) -> None:
        """
        Answers any of the 5 CelLab questions for arbitrary N using SimulationAnalyzer.
        The simulation runs in a background thread on a copy of the grid, so the window
        stays responsive and shows a spinner; _poll_question shows the answer when done.
        """
        if self._qa_job is not None:
            return
        self.stop()
        q_idx = self.qa_combo.currentIndex()
        n = int(self.qa_n_spin.value())
        pattern = None
        if q_idx == 2:
            try:
                pattern = self._parse_pattern(self.qa_pattern_input.toPlainText(), self.ca.num_states)
            except ValueError as err:
                self.qa_output.setPlainText(f"Q3 invalid pattern: {err}")
                return

        # Independent copy of the displayed grid (its index 0 = the current generation)
        sim = self.ca.clone()
        sim.history = []
        job = {
            "q": q_idx, "n": n, "ca": self.ca, "generation": self.generation,
            "result": None, "error": None, "done": False, "start": time.perf_counter(),
        }

        def work() -> None:
            try:
                job["result"] = self._answer_question(q_idx, n, sim, pattern)
            except Exception as error:  # shown in the answer box
                job["error"] = error
            finally:
                job["done"] = True

        self._qa_job = job
        self._set_question_busy(True)
        self._poll_question()
        threading.Thread(target=work, daemon=True).start()
        self.qa_poll_timer.start()

    @staticmethod
    def _answer_question(q_idx: int, n: int, sim: CellularAutomaton, pattern):
        """Runs in the background thread. Uses only `sim`, never the window or its grid."""
        if q_idx == 0:  # Q1: the N new generations, to be put on the canvas afterwards
            sim.run(n)
            return sim.history[1:] + [sim.grid]
        if q_idx == 1:
            return SimulationAnalyzer.reaches_stable_state(sim, max_steps=n)
        if q_idx == 2:
            return SimulationAnalyzer.pattern_occurs(sim, pattern, max_steps=n)
        if q_idx == 3:
            return SimulationAnalyzer.state_after_n(sim, n)
        return SimulationAnalyzer.detect_cycle(sim, max_steps=n)

    def _set_question_busy(self, busy: bool) -> None:
        for widget in (self.ask_button, self.qa_combo, self.qa_n_spin, self.qa_pattern_input):
            widget.setEnabled(not busy)
        if busy:
            self.qa_spinner.start()
            self.qa_busy_label.show()
        else:
            self.qa_spinner.stop()
            self.qa_busy_label.hide()

    def _poll_question(self) -> None:
        """Called every 100 ms while a question runs: updates the timer, then shows the answer."""
        job = self._qa_job
        if job is None:
            self.qa_poll_timer.stop()
            return
        elapsed = time.perf_counter() - job["start"]
        if not job["done"]:
            self.qa_busy_label.setText(f"Running Q{job['q'] + 1} for N = {job['n']}…  {elapsed:.1f} s")
            return

        self.qa_poll_timer.stop()
        self._qa_job = None
        self._set_question_busy(False)
        if job["error"] is not None:
            self.qa_output.setPlainText(f"Q{job['q'] + 1} failed: {job['error']}")
            return

        q_idx, n, result, gen = job["q"], job["n"], job["result"], job["generation"]
        changed = job["ca"] is not self.ca or gen != self.generation
        if changed and q_idx == 0:
            self.qa_output.setPlainText(
                "Q1: the grid changed while it was running, so the result was not applied. Ask again."
            )
            return

        if q_idx == 0:  # Q1: State after N steps (advance live grid by N steps)
            for grid in result:
                self.ca.history.append(self.ca.grid)
                self.ca.grid = grid
                self.generation += 1
                self.check_for_cycle()
            del self.ca.history[:-MAX_HISTORY]
            self.refresh()
            counts = ", ".join(
                f"{name}: {self.ca.grid.count_cells_of_type(s)}"
                for s, name in enumerate(self.game.state_names)
            )
            text = (
                f"Q1: Advanced +{n} steps (gen {gen} -> {self.generation}).\n"
                f"Grid updated on canvas.\nCounts: {counts}"
            )
        elif q_idx == 1:  # Q2: Reaches stable state?
            text = (f"Q2: Reaches stable state at +{result} steps (gen {gen + result})."
                    if result is not None else f"Q2: Does NOT stabilize within {n} steps.")
        elif q_idx == 2:  # Q3: Pattern occurs?
            text = (f"Q3: Pattern FOUND at +{result} steps (gen {gen + result})."
                    if result is not None else f"Q3: Pattern NOT found within {n} steps.")
        elif q_idx == 3:  # Q4: Cell counts after N steps
            counts = "\n".join(
                f"  {name}: {result.count_cells_of_type(s)}"
                for s, name in enumerate(self.game.state_names)
            )
            text = f"Q4: Cell counts after +{n} steps (gen {gen + n}):\n{counts}"
        else:  # Q5: Enters a cycle?
            if result is not None:
                start_rel, period = result
                text = (f"Q5: Enters a cycle at +{start_rel} steps (gen {gen + start_rel}),\n"
                        f"period length = {period}.")
            else:
                text = f"Q5: No cycle detected within {n} steps."

        if changed:
            text += f"\n(Answer for the grid as it was at generation {gen}, before it changed.)"
        self.qa_output.setPlainText(f"{text}\nComputed in {elapsed:.1f} s.")

    # ---- neural network (Deliverable 3) ---------------------------------

    def _update_nn_controls(self) -> None:
        has_fate = self.predictor is not None and self.predictor.has_fate_model(self.game.key)
        self.predict_fate_button.setEnabled(has_fate)

        if self.predictor is None:
            # Say which Python is running, so a missing install is easy to fix
            self.nn_output.setPlainText(
                f"PyTorch not available, NN features disabled ({TORCH_ERROR}).\n"
                f"This window runs: {sys.executable}\n"
                f"Fix: \"{sys.executable}\" -m pip install -r requirements-ml.txt"
            )
        elif not has_fate:
            self.nn_output.setPlainText(f"No trained FateCNN checkpoint found for '{self.game.key}'.")

    def predict_fate_nn(self) -> None:
        """Predicts Q2, Q4, Q5 in 1 forward pass from the current grid (0 simulation steps)."""
        if self.predictor is None:
            return
        pred = self.predictor.predict_fate(self.game.key, self.ca.grid.cells, self.ca.num_states)
        counts_str = ", ".join(
            f"{name}: ~{cnt}" for name, cnt in zip(self.game.state_names, pred.predicted_counts)
        )
        cycle_ans = "Yes" if pred.cycle_prob >= 0.5 else "No"
        stable_ans = "Yes" if pred.stable_prob >= 0.5 else "No"
        self.nn_output.setPlainText(
            "\n".join([
                f"[FateCNN — 0 sim steps, {self.ca.width}x{self.ca.height}]",
                f"Q5 Cycle (<=25):  {cycle_ans} ({pred.cycle_prob * 100:.1f}%)",
                f"Q2 Stable (<=25): {stable_ans} ({pred.stable_prob * 100:.1f}%)",
                f"Q4 Counts (+25):  {counts_str}",
            ])
        )

    def verify_exact_25(self) -> None:
        """Runs exact SimulationAnalyzer on a fresh 25-step clone from the current grid."""
        probe = CellularAutomaton(
            width=self.ca.width,
            height=self.ca.height,
            num_states=self.ca.num_states,
            rules=list(self.ca.rules),
            initial_grid=self.ca.grid,
            boundary_mode=self.ca.boundary_mode,
            neighborhood=self.ca.neighborhood,
            name=self.ca.name,
        )
        cycle = SimulationAnalyzer.detect_cycle(probe, max_steps=25)
        stable = SimulationAnalyzer.reaches_stable_state(probe, max_steps=25)
        end_grid = SimulationAnalyzer.state_after_n(probe, 25)
        counts_str = ", ".join(
            f"{name}: {end_grid.count_cells_of_type(s)}"
            for s, name in enumerate(self.game.state_names)
        )
        cyc_txt = f"Yes (start={cycle[0]}, len={cycle[1]})" if cycle else "No (within 25)"
        stb_txt = f"Yes (at +{stable})" if stable is not None else "No (within 25)"
        self.nn_output.setPlainText(
            "\n".join([
                f"[Exact Simulator — 25 steps from gen {self.generation}]",
                f"Q5 Cycle (<=25):  {cyc_txt}",
                f"Q2 Stable (<=25): {stb_txt}",
                f"Q4 Counts (+25):  {counts_str}",
            ])
        )

    def _show_storage_message(self, text: str, error: bool = False) -> None:
        color = "#ff6b6b" if error else "#a9abb6"
        self.storage_message.setText(f'<span style="color:{color}">{text}</span>')
        self.storage_message.show()

    # ---- painting cells -------------------------------------------------

    def on_cell_pressed(self, r: int, c: int) -> None:
        # Click cycles the cell to its next state; dragging paints that same state
        self.paint_state = (self.ca.grid.get(r, c) + 1) % self.ca.num_states
        self.ca.set_cell(r, c, self.paint_state)
        self.reset_cycle_tracking()
        self.refresh()

    def on_cell_dragged(self, r: int, c: int) -> None:
        self.ca.set_cell(r, c, self.paint_state)
        self.reset_cycle_tracking()
        self.refresh()

    # ---- tests ----------------------------------------------------------

    def run_tests(self) -> None:
        suite = unittest.TestLoader().discover(
            start_dir=str(PROJECT_ROOT / "tests"), top_level_dir=str(PROJECT_ROOT)
        )
        result = _RecordingResult()
        suite.run(result)

        failed = len(result.failures) + len(result.errors)
        if failed == 0:
            self.test_summary.setText(f'<span style="color:#7cd992">✔ All {result.testsRun} tests passed</span>')
        else:
            self.test_summary.setText(
                f'<span style="color:#ff6b6b">✘ {failed} of {result.testsRun} tests failed</span>'
            )
        lines = list(result.lines)
        for test, trace in result.failures + result.errors:
            lines.append(f"\n--- {_short_name(test)} ---\n{trace}")
        self.test_output.setPlainText("\n".join(lines))

    # ---- natural language ----------------------------------------------

    def convert_rules(self) -> None:
        text = self.nl_input.toPlainText().strip()
        if not text:
            self.nl_message.setText("Type a rule first.")
            return
        try:
            rules = nlp.parse_rules(text, self.ca.num_states)
        except NotImplementedError:
            self.nl_message.setText(
                "The NLP parser isn't built yet (planned for L13). Your text is kept."
            )
            return

        try:
            # Rebuilding the automaton checks that the new rules use valid states
            self.ca = CellularAutomaton(
                width=self.ca.width,
                height=self.ca.height,
                num_states=self.ca.num_states,
                rules=rules,
                initial_grid=self.ca.grid,
                boundary_mode=self.ca.boundary_mode,
                neighborhood=self.ca.neighborhood,
                name="Custom rules",
            )
        except ValueError as error:
            self.nl_message.setText(f"Invalid rules: {error}")
            return
        self.nl_message.setText(f"Loaded {len(rules)} rule(s) from your text.")
        self.reset_cycle_tracking()
        self.refresh()
