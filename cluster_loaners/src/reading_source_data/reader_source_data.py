from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd


class FileReader(ABC):
    """Base strategy for reading source data into a pandas DataFrame."""

    @abstractmethod
    def read(self, file_path: str | Path, **kwargs: Any) -> "pd.DataFrame":
        """Read source data from file_path."""


class ExcelReader(FileReader):
    """Read tabular source data from Excel files."""

    SUPPORTED_EXTENSIONS = {".xls", ".xlsx", ".xlsm", ".xlsb", ".odf", ".ods", ".odt"}

    def read(self, file_path: str | Path, **kwargs: Any) -> "pd.DataFrame":
        path = Path(file_path)
        self._validate_file(path)

        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "ExcelReaderStrategy requires pandas and an Excel engine. "
                "Install them with: pip install pandas openpyxl"
            ) from exc

        return pd.read_excel(path, **kwargs)

    def _validate_file(self, file_path: Path) -> None:
        if not file_path.exists():
            raise FileNotFoundError(f"Source file does not exist: {file_path}")

        if not file_path.is_file():
            raise ValueError(f"Source path is not a file: {file_path}")

        if file_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(self.SUPPORTED_EXTENSIONS))
            raise ValueError(
                f"Unsupported Excel file extension '{file_path.suffix}'. "
                f"Supported extensions: {supported}"
            )


class SourceDataReader:
    """Context object that reads source data using the selected strategy."""

    def __init__(self, strategy: FileReader):
        self.strategy = strategy

    def set_strategy(self, strategy: FileReader) -> None:
        self.strategy = strategy

    def read_data(self, file_path: str | Path, **kwargs: Any) -> "pd.DataFrame":
        return self.strategy.read(file_path, **kwargs)


def create_reader_for_file(file_path: str | Path) -> SourceDataReader:
    """Create a source data reader using a strategy selected by file extension."""
    path = Path(file_path)

    if path.suffix.lower() in ExcelReader.SUPPORTED_EXTENSIONS:
        return SourceDataReader(ExcelReader())

    raise ValueError(f"No reader strategy registered for extension '{path.suffix}'")
