"""
TrustedScriptsManager for the Python Script widget.

Manages hashes of trusted scripts and the related security dialog.

Scripts are identified by the SHA256 hash of their text. A script that is
restored from widget settings (e.g. when a workflow is loaded) is not
trusted by default: the user must review and confirm it before it can be
run. Confirmed hashes are persisted in QSettings, so a script only needs
to be confirmed once. User-authored scripts may be persisted when their
workflow is saved.
"""

import hashlib
import os
from enum import Enum
from typing import Iterable

from AnyQt.QtCore import Qt, QSettings
from AnyQt.QtGui import (
    QColor, QFontDatabase, QTextCharFormat, QTextCursor,
)
from AnyQt.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QHBoxLayout, QLabel,
    QPlainTextEdit, QStyle, QTextEdit, QVBoxLayout, QWidget,
)
from qtconsole.pygments_highlighter import PygmentsHighlighter

from Orange.widgets.settings import widget_settings_dir
from Orange.widgets.utils.settings import (
    QSettings_readArray, QSettings_writeArray,
)


class TrustDecision(Enum):
    """Decision made in the untrusted-script confirmation dialog."""
    CANCEL = 0
    ALWAYS_ALLOW = 2


def contains_surrogates(script: str) -> bool:
    """Return True if the script contains UTF-16 surrogate code points."""
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in script)


def format_script_for_display(
        script: str) -> tuple[str, list[tuple[int, int]]]:
    r"""Return an ASCII-safe view of `script` and the inserted escape spans.

    Newlines and printable ASCII are preserved; all other characters are
    rendered as Python-style ``\uXXXX`` / ``\UXXXXXXXX`` escapes. Spans
    cover only the inserted escapes so they can be highlighted by the UI.
    """
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    for ch in script:
        code = ord(ch)
        if ch == "\n" or 0x20 <= code <= 0x7e:
            text = ch
        else:
            if code <= 0xffff:
                text = f"\\u{code:04x}"
            else:
                text = f"\\U{code:08x}"
            spans.append((pos, len(text)))
        parts.append(text)
        pos += len(text)
    return "".join(parts), spans


class UntrustedScriptDialog(QDialog):
    """Security dialog for reviewing an untrusted script before running it.

    The dialog presents the full text of the script so that the user can
    review it. The script may only be run after the user explicitly
    confirms; cancelling is the default action.
    """

    def __init__(
            self, parent: QWidget | None = None, script: str = "",
        ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Security Warning")
        self.decision = TrustDecision.CANCEL

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        message_layout = QHBoxLayout()
        message_layout.setSpacing(12)
        icon = QLabel(self)
        icon.setPixmap(
            self.style().standardIcon(
                QStyle.SP_MessageBoxWarning).pixmap(64, 64))
        message_layout.addWidget(icon, 0, Qt.AlignTop)

        text_layout = QVBoxLayout()
        text_layout.setSpacing(8)

        def add_text(text):
            text_layout.addWidget(
                QLabel(
                    text, self,
                    wordWrap=True,
                    textFormat=Qt.RichText,
                    textInteractionFlags=Qt.TextSelectableByMouse,
                )
            )

        add_text(
            "<bold>This file contains executable code that could harm your device "
            "or compromise your data.<br/>"
            "Review the script below and run it only if you trust its source.</bold>")
        add_text(
            "Non-ASCII and control characters are shown as escape "
            "sequences with a red background.")
        add_text(
            "Only select <b>Always Allow</b> if you trust the source "
            "of the script.")

        message_layout.addLayout(text_layout, 1)
        layout.addLayout(message_layout)

        self.scriptView = QPlainTextEdit(
            self, readOnly=True, lineWrapMode=QPlainTextEdit.NoWrap
        )

        self.scriptView.setFont(
            QFontDatabase.systemFont(QFontDatabase.FixedFont)
        )
        self._highlighter = PygmentsHighlighter(self.scriptView.document())
        app = QApplication.instance()
        dark_mode = bool(app and app.property("darkMode"))
        self._highlighter.set_style("monokai" if dark_mode else "default")
        display_text, escape_spans = format_script_for_display(script)
        self.scriptView.setPlainText(display_text)
        self._highlight_escapes(escape_spans)
        layout.addWidget(self.scriptView, 1)

        buttons = QDialogButtonBox(self)
        always_button = buttons.addButton(
            "Always Allow", QDialogButtonBox.AcceptRole)
        always_button.setToolTip(
            "Run the script and save it as trusted in user settings.")
        cancel_button = buttons.addButton(
            "Don't Run", QDialogButtonBox.RejectRole)
        cancel_button.setToolTip("Do not run the script.")
        always_button.clicked.connect(
            lambda: self._finish(TrustDecision.ALWAYS_ALLOW))
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        # Cancelling is the default action (the Escape key rejects).
        always_button.setDefault(False)
        cancel_button.setDefault(True)

        self.resize(640, 480)

    def _highlight_escapes(self, spans: list[tuple[int, int]]) -> None:
        selection_format = QTextCharFormat()
        selection_format.setBackground(QColor(Qt.red))
        selection_format.setForeground(QColor(Qt.white))
        document = self.scriptView.document()
        selections = []
        for start, length in spans:
            cursor = QTextCursor(document)
            cursor.setPosition(start)
            cursor.setPosition(start + length, QTextCursor.KeepAnchor)
            selection = QTextEdit.ExtraSelection()
            selection.cursor = cursor
            selection.format = selection_format
            selections.append(selection)
        self.scriptView.setExtraSelections(selections)

    def _finish(self, decision: TrustDecision) -> None:
        self.decision = decision
        self.accept()


class TrustedScriptsManager:
    """Manages trusted script hashes and related security dialogs.

    Handles computing SHA256 hashes of script texts and persisting trusted
    hashes in QSettings.
    """
    #: Maximum number of trusted script hashes kept in QSettings.
    MAX_TRUSTED_SCRIPTS = 100

    def __init__(self, trusted_scripts: Iterable[str] = ()) -> None:
        #: Hashes of scripts that are always trusted (e.g. the default
        #: script bundled with the widget). These are not persisted.
        self._default_hashes = {
            self.script_hash(script)
            for script in trusted_scripts if script
        }
        #: Hashes of scripts trusted in this session only.
        self._session_hashes: set[str] = set()
        #: Hashes of scripts authored by the user; persistable on workflow save.
        self._user_authored_hashes: set[str] = set()

    def _settings(self) -> QSettings:
        settings_dir = widget_settings_dir(versioned=False)
        os.makedirs(settings_dir, exist_ok=True)
        path = os.path.join(settings_dir, "trusted-scripts.ini")
        settings = QSettings(path, QSettings.IniFormat)
        settings.beginGroup("security.trusted-scripts")
        return settings

    @staticmethod
    def script_hash(script: str) -> str:
        """Compute the SHA256 hash of the exact script text."""
        if contains_surrogates(script):
            raise ValueError("Script contains surrogate code points")
        return hashlib.sha256(script.encode("utf-8")).hexdigest()

    def _load_entries(self) -> list[dict]:
        """Return the stored `{"hash"}` entries in insertion order."""
        settings = self._settings()
        entries = QSettings_readArray(settings, "items", {"hash": str})
        settings.endGroup()
        return entries

    def _save_entries(self, entries: list[dict]) -> None:
        """Persist the `{"hash"}` entries to QSettings."""
        settings = self._settings()
        QSettings_writeArray(settings, "items", entries)
        settings.endGroup()

    def trusted_hashes(self) -> set[str]:
        """Return the set of trusted script hashes from QSettings."""
        return {entry["hash"] for entry in self._load_entries()}

    def is_trusted(self, script: str) -> bool:
        """Return True if the given script text is trusted."""
        try:
            script_hash = self.script_hash(script)
        except ValueError:
            return False
        return (script_hash in self._default_hashes
                or script_hash in self._session_hashes
                or script_hash in self.trusted_hashes())

    def persist_session_trusted(self, script: str) -> bool:
        """Persist the script if user authored and trusted in this session.

        Returns True if the trusted hash was added to QSettings.
        """
        try:
            script_hash = self.script_hash(script)
        except ValueError:
            return False
        if script_hash not in self._user_authored_hashes:
            return False
        if (script_hash in self._default_hashes
                or script_hash in self.trusted_hashes()):
            return False
        self.add_trusted_hash(script_hash)
        return True

    def trust_for_session(
            self, script: str, *, user_authored: bool = False) -> None:
        """Trust the given script text for the current session only.

        Session-trusted scripts are not persisted to QSettings unless they
        are marked `user_authored`, in which case saving the workflow may
        persist them.
        """
        script_hash = self.script_hash(script)
        self._session_hashes.add(script_hash)
        if user_authored:
            self._user_authored_hashes.add(script_hash)

    def add_trusted_hash(self, hash_str: str) -> None:
        """Add a script hash to the trusted list in QSettings.

        The trusted list is capped at `MAX_TRUSTED_SCRIPTS` entries; when
        it overflows, the oldest entries are discarded first.
        """
        # Deduplicate so a repeated hash moves to the end (most recent).
        entries = [e for e in self._load_entries() if e["hash"] != hash_str]
        entries.append({"hash": hash_str})
        self._save_entries(entries[-self.MAX_TRUSTED_SCRIPTS:])

    def security_warning_dialog(
            self, script: str, parent: QWidget | None = None,
    ) -> UntrustedScriptDialog:
        """Return a security warning dialog for an untrusted script."""
        return UntrustedScriptDialog(parent, script)