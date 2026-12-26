"""
test_gui.py - Automated unit and integration tests for the Uma Chibi 3D Studio GUI.
"""

import unittest
from pathlib import Path
import sys

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gui.app import UmaChibiStudioApp
from gui.theme import get_resource_path
from uma_core.chara_names import get_chara_name


class TestGUIApp(unittest.TestCase):
    """Automated tests for GUI components, event loop, and filtering."""

    @classmethod
    def setUpClass(cls):
        try:
            # Initialize a withdrawn app instance for test suite
            cls.app = UmaChibiStudioApp()
            cls.app.withdraw()
            cls.app.update()
        except Exception as e:
            raise unittest.SkipTest(f"Skipping GUI tests (display/Tkinter unavailable): {e}")

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "app") and cls.app:
            try:
                cls.app.destroy()
            except Exception:
                pass

    def test_gui_initialization_defaults(self):
        """Validates that initial UI state, widgets, and checkboxes are properly configured."""
        self.assertIsNotNone(self.app.meta_entry)
        self.assertIsNotNone(self.app.data_entry)
        self.assertIsNotNone(self.app.out_entry)

        # Checkbox defaults
        self.assertEqual(self.app.chk_assembled.get(), 1)
        self.assertEqual(self.app.chk_rigged.get(), 0)
        self.assertEqual(self.app.chk_hair.get(), 1)
        self.assertEqual(self.app.chk_body.get(), 1)
        self.assertEqual(self.app.chk_face.get(), 1)
        self.assertEqual(self.app.chk_tail.get(), 1)
        self.assertIsNotNone(self.app.anim_entry)

    def test_search_filtering(self):
        """Tests live character searching by name, ID, and tag."""
        sample_chars = [
            {"chara_id": "1001_00", "tag": "mchr1001_00", "hash": "abcd1234efgh5678", "key": 12345},
            {"chara_id": "1005_00", "tag": "mchr1005_00", "hash": "9876fedc5432ba00", "key": 67890},
            {"chara_id": "1007_00", "tag": "mchr1007_00", "hash": "1122334455667788", "key": 11111},
        ]
        self.app._populate_character_list(sample_chars)
        self.assertEqual(len(self.app.characters), 3)

        # 1. Search by Name "Fuji Kiseki"
        self.app.search_entry.delete(0, "end")
        self.app.search_entry.insert(0, "Fuji Kiseki")
        self.app._on_search_changed()
        self.assertEqual(len(self.app.filtered_characters), 1)
        self.assertEqual(self.app.filtered_characters[0]["chara_id"], "1005_00")

        # 2. Search by ID "1007"
        self.app.search_entry.delete(0, "end")
        self.app.search_entry.insert(0, "1007")
        self.app._on_search_changed()
        self.assertEqual(len(self.app.filtered_characters), 1)
        self.assertEqual(self.app.filtered_characters[0]["chara_id"], "1007_00")

        # 3. Search by tag "mchr1001"
        self.app.search_entry.delete(0, "end")
        self.app.search_entry.insert(0, "mchr1001")
        self.app._on_search_changed()
        self.assertEqual(len(self.app.filtered_characters), 1)
        self.assertEqual(self.app.filtered_characters[0]["chara_id"], "1001_00")

        # 4. Clear search
        self.app._on_clear_search_clicked()
        self.assertEqual(len(self.app.filtered_characters), 3)

    def test_selection_and_batch_actions(self):
        """Tests selecting individual cards, selecting all, and clearing selection."""
        sample_chars = [
            {"chara_id": "1001_00", "tag": "mchr1001_00", "hash": "abcd", "key": 123},
            {"chara_id": "1005_00", "tag": "mchr1005_00", "hash": "efgh", "key": 456},
        ]
        self.app._populate_character_list(sample_chars)

        # Select all
        self.app._on_select_all_clicked()
        self.assertEqual(len(self.app.selected_cids), 2)
        self.assertIn("1001_00", self.app.selected_cids)
        self.assertIn("1005_00", self.app.selected_cids)

        # Clear selection
        self.app._on_deselect_all_clicked()
        self.assertEqual(len(self.app.selected_cids), 0)

    def test_queue_message_processing(self):
        """Tests that messages sent to msg_queue properly update UI state."""
        # 1. Log message
        self.app.msg_queue.put(("log", "Test GUI log entry"))
        # 2. Progress update
        self.app.msg_queue.put(("progress", (0.75, "Compiling test...")))

        self.app._process_queue()

        self.assertAlmostEqual(self.app.progress_bar.get(), 0.75, places=2)
        self.assertEqual(self.app.progress_lbl.cget("text"), "Compiling test...")
        self.assertIn("Test GUI log entry", self.app.log_box.get("1.0", "end"))

    def test_chara_names_coverage(self):
        """Verifies character database helper resolution."""
        self.assertEqual(get_chara_name("1001"), "Special Week")
        self.assertEqual(get_chara_name("1005_00"), "Fuji Kiseki")
        self.assertEqual(get_chara_name("mchr1007_00"), "Gold Ship")
        self.assertIn("Uma Musume #9999", get_chara_name("9999"))

    def test_resource_path_helper(self):
        """Verifies resource path helper resolves correctly."""
        p = get_resource_path("uma_core/sqlite3mc_x64.dll")
        self.assertTrue(p.exists())


    def test_queue_error_recovery(self):
        """Validates that error messages in worker queue reset busy state and re-enable buttons."""
        self.app.is_busy = True
        self.app.extract_btn.configure(state="disabled")
        self.app.extract_all_btn.configure(state="disabled")

        self.app.msg_queue.put(("error", "Simulated failure"))
        self.app._process_queue()

        self.assertFalse(self.app.is_busy)
        self.assertEqual(self.app.extract_btn.cget("state"), "normal")
        self.assertEqual(self.app.extract_all_btn.cget("state"), "normal")
        self.assertIn("Simulated failure", self.app.progress_lbl.cget("text"))

    def test_empty_export_components_validation(self):
        """Verifies that attempting extraction with no components selected warns and aborts."""
        self.app.active_cid = "1001_00"
        try:
            self.app.chk_assembled.deselect()
            self.app.chk_rigged.deselect()
            self.app.chk_hair.deselect()
            self.app.chk_body.deselect()
            self.app.chk_face.deselect()
            self.app.chk_tail.deselect()
            self.app.anim_entry.delete(0, "end")

            self.app.is_busy = False
            self.app._on_extract_selected_clicked()
            self.assertFalse(self.app.is_busy)
            self.assertIn("No export components selected", self.app.log_box.get("1.0", "end"))
        finally:
            # Always restore defaults
            self.app.chk_assembled.select()
            self.app.chk_hair.select()
            self.app.chk_body.select()
            self.app.chk_face.select()
            self.app.chk_tail.select()

    def test_selection_counter_filtered_formatting(self):
        """Verifies selection counter does not display impossible ratios like '2 / 1 selected'."""
        sample_chars = [
            {"chara_id": "1001_00", "tag": "mchr1001_00", "hash": "abcd", "key": 123},
            {"chara_id": "1005_00", "tag": "mchr1005_00", "hash": "efgh", "key": 456},
            {"chara_id": "1007_00", "tag": "mchr1007_00", "hash": "ijkl", "key": 789},
        ]
        self.app._populate_character_list(sample_chars)
        self.app.selected_cids = {"1001_00", "1005_00"}

        # Filter down to only Fuji Kiseki (1005)
        self.app.search_entry.delete(0, "end")
        self.app.search_entry.insert(0, "Fuji")
        self.app._on_search_changed()

        counter_text = self.app.selection_count_lbl.cget("text")
        self.assertNotIn("2 / 1 selected", counter_text)
        self.assertIn("1 / 1 shown", counter_text)

        # Clear search
        self.app._on_clear_search_clicked()

    def test_costume_selector_initialization(self):
        """Validates that costume selector is present and defaults to auto."""
        self.assertIsNotNone(self.app.costume_option)
        self.assertIn("auto", self.app.costume_option.get().lower())

    def test_empty_search_results_card(self):
        """Tests that searching with zero matches displays a friendly empty state card."""
        self.app.search_entry.delete(0, "end")
        self.app.search_entry.insert(0, "NonExistentUma12345")
        self.app._on_search_changed()
        self.assertEqual(len(self.app.filtered_characters), 0)
        self.app._on_clear_search_clicked()

    def test_bundle_file_resolution_supports_dat_subpath(self):
        """Verifies AssetRecord resolves correctly when data_root is Persistent vs Persistent/dat."""
        from uma_core.meta_reader import AssetRecord
        rec = AssetRecord("m", "n", "HASH1234567890", 100, 1)
        p1 = rec.get_bundle_file(Path("/games/Persistent"))
        self.assertEqual(p1, Path("/games/Persistent/dat/HA/HASH1234567890"))

        p2 = rec.get_bundle_file(Path("/games/Persistent/dat"))
        self.assertEqual(p2, Path("/games/Persistent/dat/HA/HASH1234567890"))


if __name__ == "__main__":
    unittest.main()
