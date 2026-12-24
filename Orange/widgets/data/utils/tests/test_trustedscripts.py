"""
Tests for the trusted scripts utility module.
"""
# pylint: disable=protected-access
import os
import tempfile
import unittest
from unittest.mock import patch

from AnyQt.QtCore import QSettings

from Orange.widgets.data.utils.trustedscripts import (
    TrustedScriptsManager, format_script_for_display,
)


class TestTrustedScriptsManager(unittest.TestCase):
    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".ini")
        os.close(fd)
        self.addCleanup(os.unlink, self.path)
        self.qsettings = QSettings(self.path, QSettings.IniFormat)

        def settings(_self):
            self.qsettings.beginGroup("security.trusted-scripts")
            return self.qsettings

        patcher = patch.object(TrustedScriptsManager, "_settings", settings)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.manager = TrustedScriptsManager()

    def test_untrusted_by_default(self):
        self.assertFalse(self.manager.is_trusted("print(42)"))
        self.assertEqual(self.manager.trusted_hashes(), set())

    def test_add_and_is_trusted(self):
        script = "print(42)"
        hash_str = TrustedScriptsManager.script_hash(script)
        self.manager.add_trusted_hash(hash_str)
        self.assertEqual(self.manager.trusted_hashes(), {hash_str})
        self.assertTrue(self.manager.is_trusted(script))
        # adding the same hash again does not duplicate it
        self.manager.add_trusted_hash(hash_str)
        self.assertEqual(self.manager.trusted_hashes(), {hash_str})

    def test_different_scripts_are_untrusted(self):
        self.manager.add_trusted_hash(
            TrustedScriptsManager.script_hash("print(1)"))
        self.assertFalse(self.manager.is_trusted("print(2)"))

    def test_session_trust_is_not_persisted(self):
        script = "print(42)"
        self.manager.trust_for_session(script)
        self.assertTrue(self.manager.is_trusted(script))
        # not written to QSettings ...
        self.assertEqual(self.manager.trusted_hashes(), set())
        # ... and not visible to a fresh manager
        self.assertFalse(TrustedScriptsManager().is_trusted(script))

    def test_only_user_authored_session_trust_is_persisted(self):
        authored = "print('authored')"
        session = "print('session')"
        self.manager.trust_for_session(authored, user_authored=True)
        self.manager.trust_for_session(session)
        self.assertFalse(self.manager.persist_session_trusted(session))
        self.assertTrue(self.manager.persist_session_trusted(authored))
        self.assertEqual(
            self.manager.trusted_hashes(),
            {TrustedScriptsManager.script_hash(authored)})

    def test_explicitly_trusted_script_is_not_persisted_again(self):
        script = "print('explicit')"
        self.manager.add_trusted_hash(
            TrustedScriptsManager.script_hash(script))
        self.manager.trust_for_session(script, user_authored=True)
        self.assertFalse(self.manager.persist_session_trusted(script))

    def test_default_scripts_are_trusted(self):
        manager = TrustedScriptsManager(
            trusted_scripts=["default script", ""])
        self.assertTrue(manager.is_trusted("default script"))
        self.assertFalse(manager.is_trusted("other script"))
        # default scripts are not persisted in QSettings
        self.assertEqual(manager.trusted_hashes(), set())

    def test_hash_list_is_capped(self):
        with patch.object(TrustedScriptsManager, "MAX_TRUSTED_SCRIPTS", 3):
            for i in range(5):
                self.manager.add_trusted_hash(f"hash-{i}")
            hashes = self.manager.trusted_hashes()
        self.assertEqual(len(hashes), 3)
        # the oldest entries are discarded first
        for i in range(2):
            self.assertNotIn(f"hash-{i}", hashes)
        for i in range(2, 5):
            self.assertIn(f"hash-{i}", hashes)

    def test_script_hash(self):
        # the hash is the sha256 of the utf-8 encoded script text
        self.assertEqual(
            TrustedScriptsManager.script_hash(""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        self.assertEqual(
            TrustedScriptsManager.script_hash("print(42)"),
            TrustedScriptsManager.script_hash("print(42)"))
        self.assertNotEqual(
            TrustedScriptsManager.script_hash("print(42)"),
            TrustedScriptsManager.script_hash("print(43)"))

    def test_script_hash_matches_exact_text(self):
        script = "print(1)\nprint(2)\n"
        expected = TrustedScriptsManager.script_hash(script)
        self.manager.add_trusted_hash(expected)
        self.assertTrue(self.manager.is_trusted(script))
        for variant in (
                script.replace("\n", "\r\n"),
                script.replace("\n", "\r"),
                script.replace("\n", "\u2028"),
                script.replace("\n", "\u2029")):
            self.assertNotEqual(
                TrustedScriptsManager.script_hash(variant), expected)
            self.assertFalse(self.manager.is_trusted(variant))

    def test_format_script_for_display(self):
        script = "a\u00e9\tb\u202ec\n\\u202e\U0001f600"
        display, spans = format_script_for_display(script)
        self.assertEqual(
            display, "a\\u00e9\\u0009b\\u202ec\n\\u202e\\U0001f600")
        self.assertEqual(
            [display[start:start + length] for start, length in spans],
            ["\\u00e9", "\\u0009", "\\u202e", "\\U0001f600"])
        # a literal backslash-u escape in the source is not a span
        self.assertEqual(len(spans), 4)

    def test_format_script_for_display_keeps_printable_ascii(self):
        script = "print('x')  # comment\n"
        display, spans = format_script_for_display(script)
        self.assertEqual(display, script)
        self.assertEqual(spans, [])

    def test_surrogates_are_rejected(self):
        script = "print('executed')\ud800"
        self.assertFalse(self.manager.is_trusted(script))
        with self.assertRaises(ValueError):
            self.manager.script_hash(script)
        with self.assertRaises(ValueError):
            self.manager.trust_for_session(script)


if __name__ == "__main__":
    unittest.main()