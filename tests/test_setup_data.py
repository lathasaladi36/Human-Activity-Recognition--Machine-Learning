import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.setup_data import DATASET_NAME, REQUIRED_FILES, setup_dataset


class SetupDataTests(unittest.TestCase):
    def test_installs_nested_uci_archive_over_empty_placeholder(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            data_dir = root / "data"
            data_dir.write_text("")

            inner_bytes = io.BytesIO()
            with ZipFile(inner_bytes, "w", ZIP_DEFLATED) as inner_archive:
                for relative_path in REQUIRED_FILES:
                    inner_archive.writestr(
                        f"{DATASET_NAME}/{relative_path}",
                        "placeholder dataset row\n",
                    )

            outer_bytes = io.BytesIO()
            with ZipFile(outer_bytes, "w", ZIP_DEFLATED) as outer_archive:
                outer_archive.writestr(f"{DATASET_NAME}.zip", inner_bytes.getvalue())

            archive_path = root / "uci-har.zip"
            archive_path.write_bytes(outer_bytes.getvalue())
            result = setup_dataset(data_dir, archive_path.as_uri())

            self.assertEqual(result, data_dir.resolve() / DATASET_NAME)
            self.assertTrue(data_dir.is_dir())
            for relative_path in REQUIRED_FILES:
                self.assertTrue((result / relative_path).is_file())

    def test_refuses_to_replace_nonempty_data_file(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            data_file = Path(temporary_dir) / "data"
            data_file.write_text("keep this")

            with self.assertRaises(FileExistsError):
                setup_dataset(data_file, "file:///unused")

            self.assertEqual(data_file.read_text(), "keep this")

    def test_does_not_download_when_dataset_is_already_installed(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            data_dir = Path(temporary_dir) / "data"
            dataset_dir = data_dir / DATASET_NAME
            for relative_path in REQUIRED_FILES:
                path = dataset_dir / relative_path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("already downloaded\n")

            with patch("scripts.setup_data.urlopen") as mocked_urlopen:
                result = setup_dataset(data_dir)

            self.assertEqual(result, dataset_dir.resolve())
            mocked_urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
