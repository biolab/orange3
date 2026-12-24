# Test methods with long descriptive names can omit docstrings
# pylint: disable=missing-docstring, unused-wildcard-import
# pylint: disable=wildcard-import, protected-access
import os
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from AnyQt.QtCore import QMimeData, QPoint, QSettings, Qt, QUrl
from AnyQt.QtGui import QColor, QDragEnterEvent
from AnyQt.QtWidgets import QDialogButtonBox, QFileDialog

from Orange.classification import LogisticRegressionLearner
from Orange.data import Table
from Orange.tests import named_file
from Orange.widgets.data.owpythonscript import (
    DEFAULT_SCRIPT,
    OWPythonScript,
    OWPythonScriptDropHandler,
    Script,
    read_file_content,
)
from Orange.widgets.data.utils.trustedscripts import (
    TrustDecision, TrustedScriptsManager, format_script_for_display,
)
from Orange.widgets.tests.base import WidgetTest
from Orange.widgets.widget import Input, OWWidget


class TestOWPythonScript(WidgetTest):
    def setUp(self):
        self.widget = self.create_widget(OWPythonScript)
        self.iris = Table("iris")
        self.learner = LogisticRegressionLearner()
        self.model = self.learner(self.iris)

    def tearDown(self):
        # clear sys.last_*, these are set/used by interactive interpreter
        sys.last_type = sys.last_value = sys.last_traceback = None
        super().tearDown()

    @WidgetTest.skipNonEnglish
    def test_inputs(self):
        """Check widget's inputs"""
        for input_, data in (("Data", self.iris),
                             ("Learner", self.learner),
                             ("Classifier", self.model),
                             ("Object", "object")):
            self.assertEqual(getattr(self.widget, input_.lower()), [])
            self.send_signal(input_, data, 1)
            self.assertEqual(getattr(self.widget, input_.lower()), [data])
            self.send_signal(input_, None, 1)
            self.assertEqual(getattr(self.widget, input_.lower()), [None])
            self.send_signal(input_, Input.Closed, 1)
            self.assertEqual(getattr(self.widget, input_.lower()), [])

    @WidgetTest.skipNonEnglish
    def test_outputs(self):
        """Check widget's outputs"""
        for signal, data in (
                ("Data", self.iris),
                ("Learner", self.learner),
                ("Classifier", self.model)):
            lsignal = signal.lower()
            self.widget.text.setPlainText("out_{0} = in_{0}".format(lsignal))
            self.send_signal(signal, data, 1)
            self.assertIs(self.get_output(signal), data)
            self.send_signal(signal, None, 1)
            self.widget.text.setPlainText("print(in_{})".format(lsignal))
            self.widget.execute_button.click()
            self.assertIsNone(self.get_output(signal))

    def test_local_variable(self):
        """Check if variable remains in locals after removed from script"""
        self.widget.text.setPlainText("temp = 42\nprint(temp)")
        self.widget.execute_button.click()
        self.assertIn("42", self.widget.console.toPlainText())
        self.widget.text.setPlainText("print(temp)")
        self.widget.execute_button.click()
        self.assertNotIn("NameError: name 'temp' is not defined",
                         self.widget.console.toPlainText())

    def test_wrong_outputs(self):
        """
        Error is shown when output variables are filled with wrong variable
        types and also output variable is set to None. (GH-2308)
        """
        self.assertEqual(len(self.widget.Error.active), 0)
        for signal, data in (
                ("Data", self.iris),
                ("Learner", self.learner),
                ("Classifier", self.model)):
            lsignal = signal.lower()
            self.send_signal(signal, data, 1)
            self.widget.text.setPlainText("out_{} = 42".format(lsignal))
            self.widget.execute_button.click()
            self.assertEqual(self.get_output(signal), None)
            self.assertTrue(hasattr(self.widget.Error, lsignal))
            self.assertTrue(getattr(self.widget.Error, lsignal).is_shown())

            self.widget.text.setPlainText("out_{0} = in_{0}".format(lsignal))
            self.widget.execute_button.click()
            self.assertIs(self.get_output(signal), data)
            self.assertFalse(getattr(self.widget.Error, lsignal).is_shown())

    def test_owns_errors(self):
        self.assertIsNot(self.widget.Error, OWWidget.Error)

    @WidgetTest.skipNonEnglish
    def test_multiple_signals(self):
        click = self.widget.execute_button.click
        console_locals = self.widget.console.locals

        titanic = Table("titanic")

        click()
        self.assertIsNone(console_locals["in_data"])
        self.assertEqual(console_locals["in_datas"], [])

        self.send_signal("Data", self.iris, 1)
        click()
        self.assertIs(console_locals["in_data"], self.iris)
        datas = console_locals["in_datas"]
        self.assertEqual(len(datas), 1)
        self.assertIs(datas[0], self.iris)

        self.send_signal("Data", titanic, 2)
        click()
        self.assertIsNone(console_locals["in_data"])
        self.assertEqual({id(obj) for obj in console_locals["in_datas"]},
                         {id(self.iris), id(titanic)})

        self.send_signal("Data", None, 2)
        click()
        datas = console_locals["in_datas"]
        self.assertEqual(len(datas), 2)
        self.assertIs(datas[0], self.iris)
        self.assertIs(datas[1], None)

        self.send_signal("Data", Input.Closed, 2)
        click()
        self.assertIs(console_locals["in_data"], self.iris)
        datas = console_locals["in_datas"]
        self.assertEqual(len(datas), 1)
        self.assertIs(datas[0], self.iris)

        self.send_signal("Data", Input.Closed, 1)
        click()
        self.assertIsNone(console_locals["in_data"])
        self.assertEqual(console_locals["in_datas"], [])

    def test_store_new_script(self):
        self.widget.text.setPlainText("42")
        self.widget.onAddScript()
        script = self.widget.text.toPlainText()
        self.assertEqual("42", script)

    def test_restore_from_library(self):
        before = self.widget.text.toPlainText()
        self.widget.text.setPlainText("42")
        self.widget.restoreSaved()
        script = self.widget.text.toPlainText()
        self.assertEqual(before, script)

    def test_store_current_script(self):
        self.widget.text.setPlainText("42")
        settings = self.widget.settingsHandler.pack_data(self.widget)
        self.widget = self.create_widget(OWPythonScript)
        script = self.widget.text.toPlainText()
        self.assertNotEqual("42", script)
        self.widget = self.create_widget(OWPythonScript, stored_settings=settings)
        script = self.widget.text.toPlainText()
        self.assertEqual("42", script)

    def test_read_file_content(self):
        with named_file("Content", suffix=".42") as fn:
            # valid file opens
            content = read_file_content(fn)
            self.assertEqual("Content", content)
            # invalid utf-8 file does not
            with open(fn, "wb") as f:
                f.write(b"\xc3\x28")
            content = read_file_content(fn)
            self.assertIsNone(content)

    def test_script_insert_mime_text(self):
        current = self.widget.text.toPlainText()
        insert = "test\n"
        cursor = self.widget.text.cursor()
        cursor.setPos(0, 0)
        mime = QMimeData()
        mime.setText(insert)
        self.widget.text.insertFromMimeData(mime)
        self.assertEqual(insert + current, self.widget.text.toPlainText())

    def test_script_insert_mime_file(self):
        with named_file("test", suffix=".42") as fn:
            previous = self.widget.text.toPlainText()
            mime = QMimeData()
            url = QUrl.fromLocalFile(fn)
            mime.setUrls([url])
            self.widget.text.insertFromMimeData(mime)
            text = self.widget.text.toPlainText().split("print('Hello world')")[0]
            self.assertTrue(
                "'" + fn + "'",
                text
            )
            self.widget.text.undo()
            self.assertEqual(previous, self.widget.text.toPlainText())

    def test_dragEnterEvent_accepts_text(self):
        with named_file("Content", suffix=".42") as fn:
            event = self._drag_enter_event(QUrl.fromLocalFile(fn))
            self.widget.dragEnterEvent(event)
            self.assertTrue(event.isAccepted())

    def test_dragEnterEvent_rejects_binary(self):
        with named_file("", suffix=".42") as fn:
            with open(fn, "wb") as f:
                f.write(b"\xc3\x28")
            event = self._drag_enter_event(QUrl.fromLocalFile(fn))
            self.widget.dragEnterEvent(event)
            self.assertFalse(event.isAccepted())

    def _drag_enter_event(self, url):
        # make sure data does not get garbage collected before it used
        # pylint: disable=attribute-defined-outside-init
        self.event_data = data = QMimeData()
        data.setUrls([QUrl(url)])
        return QDragEnterEvent(
            QPoint(0, 0), Qt.MoveAction, data,
            Qt.NoButton, Qt.NoModifier)

    def test_migrate(self):
        w = self.create_widget(OWPythonScript, {
            "libraryListSource": [Script("A", "1")],
            "__version__": 0
        })
        self.assertEqual(w.libraryListSource[0].name, "A")

    def test_restore(self):
        w = self.create_widget(OWPythonScript, {
            "scriptLibrary": [dict(name="A", script="1", filename=None)],
            "__version__": 2
        })
        self.assertEqual(w.libraryListSource[0].name, "A")

    def test_no_shared_namespaces(self):
        """
        Previously, Python Script widgets in the same schema shared a namespace.
        I (irgolic) think this is just a way to encourage users in writing
        messy workflows with race conditions, so I encourage them to share
        between Python Script widgets with Object signals.
        """
        widget1 = self.create_widget(OWPythonScript)
        widget2 = self.create_widget(OWPythonScript)

        click1 = widget1.execute_button.click
        click2 = widget2.execute_button.click

        widget1.text.setPlainText("x = 42")
        click1()

        widget2.text.setPlainText("y = 2 * x")
        click2()
        self.assertIn("NameError: name 'x' is not defined",
                      widget2.console.toPlainText())


class TestTrustedScripts(WidgetTest):
    """Test trust checks for scripts restored from settings."""

    def setUp(self):
        super().setUp()
        fd, path = tempfile.mkstemp(suffix=".ini")
        os.close(fd)
        self.addCleanup(os.unlink, path)
        qsettings = QSettings(path, QSettings.IniFormat)

        def settings(_self):
            qsettings.beginGroup("security.trusted-scripts")
            return qsettings

        patcher = patch.object(TrustedScriptsManager, "_settings", settings)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.widget = self.create_widget(OWPythonScript)

    def create_widget_with_library(self, scripts, script_text):
        return self.create_widget(OWPythonScript, {
            "scriptLibrary": [
                dict(name=name, script=script, filename=None)
                for name, script in scripts
            ],
            "scriptText": script_text,
            "currentScriptIndex": 0,
            "__version__": OWPythonScript.settings_version,
        })

    def create_widget_with_script(self, script):
        return self.create_widget_with_library([("A", script)], script)

    def patch_security_dialog(self, decision=TrustDecision.CANCEL):
        """Patch the confirmation dialog to return `decision`."""
        dialog = Mock(decision=decision)
        patcher = patch.object(
            TrustedScriptsManager, "security_warning_dialog",
            return_value=dialog)
        mock_dialog = patcher.start()
        self.addCleanup(patcher.stop)
        return mock_dialog

    @staticmethod
    def dialog_buttons(dialog):
        return {
            button.text(): button
            for button in dialog.findChild(QDialogButtonBox).buttons()
        }

    def test_restored_script_is_untrusted(self):
        script = "print('hello')"
        widget = self.create_widget_with_script(script)
        self.assertFalse(
            widget._trusted_scripts.is_trusted(widget.text.toPlainText()))
        self.assertEqual(widget._trusted_scripts.trusted_hashes(), set())

    def test_editing_untrusted_script_keeps_it_untrusted(self):
        script = "print('old')"
        widget = self.create_widget_with_script(script)
        edited = "print('new')"
        widget.text.setPlainText(edited)
        self.assertTrue(widget.text.isEnabled())
        self.assertFalse(widget._trusted_scripts.is_trusted(edited))
        mock_dialog = self.patch_security_dialog(TrustDecision.ALWAYS_ALLOW)
        widget.execute_button.click()
        mock_dialog.assert_called_once_with(edited, widget)
        self.assertIn("new", widget.console.toPlainText())

    def test_selected_library_script_requires_confirmation(self):
        script = "print('executed')"
        widget = self.create_widget_with_library(
            [("A", "other"), ("B", script)], "other")
        self.assertFalse(widget._trusted_scripts.is_trusted("other"))
        self.assertFalse(widget._trusted_scripts.is_trusted(script))
        widget.setSelectedScript(1)
        self.assertEqual(widget.text.toPlainText(), script)
        self.assertTrue(widget.text.isEnabled())
        mock_dialog = self.patch_security_dialog(TrustDecision.ALWAYS_ALLOW)
        widget.execute_button.click()
        mock_dialog.assert_called_once_with(script, widget)
        self.assertIn("executed", widget.console.toPlainText())

    def test_default_script_is_trusted(self):
        widget = self.create_widget(OWPythonScript)
        self.assertTrue(
            widget._trusted_scripts.is_trusted(widget.text.toPlainText()))
        mock_dialog = self.patch_security_dialog()
        widget.execute_button.click()
        mock_dialog.assert_not_called()
        self.assertIsInstance(self.get_output("Data", widget=widget), Table)

    def test_always_allow_persists_and_runs_after_confirmation(self):
        script = "print('executed')"
        widget = self.create_widget_with_script(script)
        mock_dialog = self.patch_security_dialog(TrustDecision.ALWAYS_ALLOW)
        widget.execute_button.click()
        mock_dialog.assert_called_once_with(script, widget)
        self.assertIn("executed", widget.console.toPlainText())
        # a confirmed script is persisted and trusted from then on ...
        self.assertIn(
            TrustedScriptsManager.script_hash(script),
            widget._trusted_scripts.trusted_hashes())
        self.assertTrue(widget._trusted_scripts.is_trusted(script))
        # ... and runs without a prompt on subsequent runs
        widget.execute_button.click()
        self.assertEqual(mock_dialog.call_count, 1)

    def test_cancelled_untrusted_script_does_not_run(self):
        script = "print('executed')"
        widget = self.create_widget_with_script(script)
        mock_dialog = self.patch_security_dialog(TrustDecision.CANCEL)
        widget.execute_button.click()
        mock_dialog.assert_called_once_with(script, widget)
        self.assertNotIn("executed", widget.console.toPlainText())
        self.assertTrue(widget.Error.untrusted_script.is_shown())
        self.assertIsNone(self.get_output("Data", widget=widget))
        # the script remains untrusted and the editor stays editable
        self.assertFalse(widget._trusted_scripts.is_trusted(script))
        self.assertTrue(widget.text.isEnabled())
        self.assertFalse(widget.text.isReadOnly())
        self.assertEqual(widget._trusted_scripts.trusted_hashes(), set())

    def test_auto_run_does_not_prompt_or_execute_untrusted_script(self):
        script = "print('executed')"
        widget = self.create_widget_with_script(script)
        mock_dialog = self.patch_security_dialog(TrustDecision.ALWAYS_ALLOW)
        self.send_signal("Data", Table("iris"), widget=widget)
        mock_dialog.assert_not_called()
        self.assertTrue(widget.Error.untrusted_script.is_shown())
        self.assertNotIn("executed", widget.console.toPlainText())

    def test_security_dialog(self):
        dialog = self.widget._trusted_scripts.security_warning_dialog(
            "print('x')")
        self.assertEqual(dialog.scriptView.toPlainText(), "print('x')")
        self.assertTrue(dialog.scriptView.isReadOnly())
        by_text = self.dialog_buttons(dialog)
        self.assertEqual(set(by_text), {"Always Allow", "Don't Run"})
        # cancelling is the default so the script is not run accidentally
        self.assertTrue(by_text["Don't Run"].isDefault())
        self.assertFalse(by_text["Always Allow"].isDefault())

    def test_security_dialog_decisions(self):
        for text, decision in (
                ("Always Allow", TrustDecision.ALWAYS_ALLOW),
                ("Don't Run", TrustDecision.CANCEL)):
            dialog = self.widget._trusted_scripts.security_warning_dialog(
                "print('x')")
            self.dialog_buttons(dialog)[text].click()
            self.assertEqual(dialog.decision, decision)

    def test_security_dialog_syntax_highlighting(self):
        dialog = self.widget._trusted_scripts.security_warning_dialog(
            "print('x')\n")
        doc = dialog.scriptView.document()
        dialog._highlighter.rehighlight()
        self.assertTrue(doc.firstBlock().layout().formats())

    def test_security_dialog_escapes_and_highlights_non_ascii(self):
        script = (
            "print('x')\t# \\tail \\u202e\n"
            "line\u202e\u00e9\U0001f600")
        dialog = self.widget._trusted_scripts.security_warning_dialog(script)
        display, _ = format_script_for_display(script)
        self.assertEqual(dialog.scriptView.toPlainText(), display)
        self.assertEqual(
            display,
            "print('x')\\u0009# \\tail \\u202e\n"
            "line\\u202e\\u00e9\\U0001f600")
        selections = dialog.scriptView.extraSelections()
        self.assertEqual(
            [selection.cursor.selectedText() for selection in selections],
            ["\\u0009", "\\u202e", "\\u00e9", "\\U0001f600"])
        for selection in selections:
            self.assertEqual(
                selection.format.background().color(), QColor(Qt.red))

    def test_restored_script_is_nfkc_normalized(self):
        script = "\uff45\uff58\uff45\uff43('print(\"normalized\")')"
        widget = self.create_widget_with_script(script)
        self.assertEqual(
            widget.text.toPlainText(), "exec('print(\"normalized\")')")
        self.assertTrue(widget.text.isEnabled())
        mock_dialog = self.patch_security_dialog()
        widget.execute_button.click()
        mock_dialog.assert_called_once_with(widget.text.toPlainText(), widget)

    def test_restored_script_with_surrogate_is_rejected(self):
        script = "print('executed')\ud800"
        widget = self.create_widget_with_script(script)
        mock_dialog = self.patch_security_dialog(TrustDecision.ALWAYS_ALLOW)
        widget.execute_button.click()
        mock_dialog.assert_not_called()
        self.assertTrue(widget.Error.invalid_script.is_shown())
        self.assertNotIn("executed", widget.console.toPlainText())
        self.assertEqual(widget._trusted_scripts.trusted_hashes(), set())

    def test_typed_script_runs_without_confirmation(self):
        script = "print('executed')"
        widget = self.create_widget(OWPythonScript)
        widget.text.setPlainText(script)
        self.assertTrue(widget._trusted_scripts.is_trusted(script))
        mock_dialog = self.patch_security_dialog()
        widget.execute_button.click()
        mock_dialog.assert_not_called()
        self.assertIn("executed", widget.console.toPlainText())
        self.assertNotIn(TrustedScriptsManager.script_hash(script),
                         widget._trusted_scripts.trusted_hashes())

    def test_edit_after_confirmation_stays_trusted(self):
        script = "print('one')"
        widget = self.create_widget_with_script(script)
        mock_dialog = self.patch_security_dialog(TrustDecision.ALWAYS_ALLOW)
        widget.execute_button.click()
        edited = "print('two')"
        widget.text.setPlainText(edited)
        self.assertTrue(widget._trusted_scripts.is_trusted(edited))
        widget.execute_button.click()
        self.assertEqual(mock_dialog.call_count, 1)
        self.assertIn("two", widget.console.toPlainText())

    def test_clearing_untrusted_script_then_typing_stays_untrusted(self):
        widget = self.create_widget_with_script("print('old')")
        self.assertFalse(widget._trusted_scripts.is_trusted("print('old')"))
        widget._trusted_scripts.add_trusted_hash(
            TrustedScriptsManager.script_hash(""))
        widget.text.setPlainText("")
        widget.text.setPlainText("print('new')")
        self.assertFalse(widget._trusted_scripts.is_trusted("print('new')"))

    def test_document_trust_is_isolated_between_scripts(self):
        widget = self.create_widget_with_library(
            [("Trusted", DEFAULT_SCRIPT), ("Untrusted", "print('u')")],
            DEFAULT_SCRIPT)
        widget.text.setPlainText("print('authored')")
        self.assertTrue(
            widget._trusted_scripts.is_trusted("print('authored')"))

        widget.setSelectedScript(1)
        self.assertEqual(widget.text.toPlainText(), "print('u')")
        widget.text.setPlainText("")
        widget.text.setPlainText("print('new')")
        self.assertFalse(widget._trusted_scripts.is_trusted("print('new')"))

        widget.setSelectedScript(0)
        self.assertEqual(widget.text.toPlainText(), "print('authored')")
        widget.text.setPlainText("print('more')")
        self.assertTrue(widget._trusted_scripts.is_trusted("print('more')"))

    def test_save_state_persists_user_authored_script(self):
        widget = self.create_widget(OWPythonScript)
        script = "print('authored')"
        widget.text.setPlainText(script)
        widget._saveState()
        self.assertIn(
            TrustedScriptsManager.script_hash(script),
            widget._trusted_scripts.trusted_hashes())

    def test_save_state_does_not_persist_restored_script(self):
        script = "print('restored')"
        widget = self.create_widget_with_script(script)
        widget._saveState()
        self.assertEqual(widget._trusted_scripts.trusted_hashes(), set())

    def test_save_state_does_not_persist_imported_script(self):
        widget = self.create_widget(OWPythonScript)
        script = "print('imported')"
        fd, path = tempfile.mkstemp(suffix=".py")
        os.close(fd)
        self.addCleanup(os.unlink, path)
        with open(path, "w", encoding="utf-8") as f:
            f.write(script)
        with patch.object(
                QFileDialog, "getOpenFileName",
                return_value=(path, "")):
            widget.onAddScriptFromFile()
        self.assertTrue(widget._trusted_scripts.is_trusted(script))
        widget._saveState()
        self.assertEqual(widget._trusted_scripts.trusted_hashes(), set())


class TestOWPythonScriptDropHandler(unittest.TestCase):
    def test_canDropFile(self):
        handler = OWPythonScriptDropHandler()
        self.assertTrue(handler.canDropFile(__file__))
        self.assertFalse(handler.canDropFile("test.tab"))

    def test_parametersFromFile(self):
        handler = OWPythonScriptDropHandler()
        r = handler.parametersFromFile(__file__)
        item = r["scriptLibrary"][0]
        self.assertEqual(item["filename"], __file__)
        scripts = [
            {
                "name": "Add",
                "script": "1 + 1",
                "filename": None,
            },
            {
                "name": os.path.basename(__file__),
                "script": "42",
                "filename": __file__,
            },
        ]
        defs = {
            "scriptLibrary": scripts,
            "__version__": 2
        }
        with patch.object(OWPythonScript.settingsHandler, "defaults", defs):
            r = handler.parametersFromFile(__file__)
        self.assertEqual(len(r["scriptLibrary"]), 2)
        item = r["scriptLibrary"][0]
        self.assertEqual(item["filename"], __file__)


if __name__ == '__main__':
    unittest.main()
