"""Download and install the UCI HAR dataset required by the project."""

from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)
DATASET_NAME = "UCI HAR Dataset"
REQUIRED_FILES = (
    "train/X_train.txt",
    "train/y_train.txt",
    "train/subject_train.txt",
    "test/X_test.txt",
    "test/y_test.txt",
    "test/subject_test.txt",
)


def _is_dataset_installed(dataset_dir):
    return all(
        (dataset_dir / relative_path).is_file()
        and (dataset_dir / relative_path).stat().st_size > 0
        for relative_path in REQUIRED_FILES
    )


def _validate_archive_paths(archive, dataset_prefix):
    dataset_members = []
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        if "\\" in member.filename or path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe path in dataset archive: {member.filename!r}")

        if not path.parts or path.parts[0] != dataset_prefix:
            continue
        if stat.S_ISLNK(member.external_attr >> 16):
            raise ValueError(f"Symbolic link in dataset archive: {member.filename!r}")
        dataset_members.append(member)

    if not dataset_members:
        raise ValueError(f"Archive does not contain a {dataset_prefix!r} directory")
    return dataset_members


def setup_dataset(data_dir=DATA_DIR, archive_url=DATASET_URL):
    """Download and extract UCI HAR into ``data/UCI HAR Dataset``."""
    data_dir = Path(data_dir).expanduser().resolve()
    dataset_dir = data_dir / DATASET_NAME

    if _is_dataset_installed(dataset_dir):
        print(f"UCI HAR dataset is already installed at {dataset_dir}")
        return dataset_dir
    if dataset_dir.exists():
        raise FileExistsError(
            f"{dataset_dir} exists but is incomplete; move it aside before setup"
        )
    if data_dir.exists() and not data_dir.is_dir():
        if not data_dir.is_file() or data_dir.stat().st_size != 0:
            raise FileExistsError(
                f"{data_dir} exists and is not an empty placeholder; "
                "move it aside before setup"
            )
        data_dir.unlink()

    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".uci-har-", dir=data_dir) as temporary_dir:
        temporary_dir = Path(temporary_dir)
        outer_archive_path = temporary_dir / "dataset.zip"
        inner_archive_path = temporary_dir / "dataset-inner.zip"

        print(f"Downloading UCI HAR dataset from {archive_url}")
        with urlopen(archive_url, timeout=60) as response:
            with outer_archive_path.open("wb") as downloaded:
                shutil.copyfileobj(response, downloaded)

        with ZipFile(outer_archive_path) as outer_archive:
            try:
                inner_member = outer_archive.getinfo(f"{DATASET_NAME}.zip")
            except KeyError as error:
                raise ValueError("UCI download does not contain the expected dataset archive") from error
            with outer_archive.open(inner_member) as source:
                with inner_archive_path.open("wb") as destination:
                    shutil.copyfileobj(source, destination)

        extracted_root = temporary_dir / "extracted"
        with ZipFile(inner_archive_path) as inner_archive:
            bad_member = inner_archive.testzip()
            if bad_member is not None:
                raise ValueError(f"Corrupt file in dataset archive: {bad_member}")
            members = _validate_archive_paths(inner_archive, DATASET_NAME)
            inner_archive.extractall(extracted_root, members=members)

        extracted_dataset = extracted_root / DATASET_NAME
        if not _is_dataset_installed(extracted_dataset):
            raise ValueError("Downloaded archive is missing one or more required UCI HAR files")

        shutil.move(str(extracted_dataset), str(dataset_dir))

    print(f"UCI HAR dataset installed at {dataset_dir}")
    return dataset_dir


if __name__ == "__main__":
    setup_dataset()
