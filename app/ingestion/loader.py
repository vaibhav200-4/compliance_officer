#app/ingestion/loader.py
from pathlib import Path
from importlib.util import find_spec
from time import perf_counter

from langchain_core.documents import Document

from app.core.logger import get_logger

logger = get_logger()
SUPPORTED_SUFFIXES = frozenset({".pdf", ".docx", ".pptx", ".csv", ".xlsx", ".txt", ".md"})
FORMAT_DEPENDENCIES = {
    ".docx": {"docx": "python-docx"}, ".pptx": {"pptx": "python-pptx"},
    ".pdf": {"pypdfium2": "pypdfium2", "PIL": "pillow"},
    ".csv": {"pandas": "pandas", "tabulate": "tabulate"},
    ".xlsx": {"pandas": "pandas", "openpyxl": "openpyxl", "tabulate": "tabulate"},
}


class ExtractionError(ValueError):
    """An actionable extraction failure safe to return to the uploader."""


def check_dependencies(suffix: str) -> None:
    missing = [package for module, package in FORMAT_DEPENDENCIES.get(suffix, {}).items() if find_spec(module) is None]
    if missing:
        raise ExtractionError(f"{suffix.upper()} extraction requires {', '.join(missing)}. Install the missing packages in the backend virtual environment.")


class DocumentLoader:
    """
    Routes documents to the appropriate extractor.

    Supported Formats
    -----------------
    OCR:
        PDF

    Office:
        DOCX, PPTX

    Tabular:
        CSV, XLSX

    Text:
        TXT, MD
    """

    def __init__(self):
        self._extractors = {}

    def load(self, file_path: str | Path) -> list[Document]:
        """
        Load a document and return LangChain Documents.
        """

        file_path = Path(file_path)

        self._validate(file_path)

        suffix = file_path.suffix.lower()

        check_dependencies(suffix)
        extractor = self._get_extractor(suffix)

        if extractor is None:
            supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
            raise ValueError(
                f"Unsupported file type '{suffix}'. "
                f"Supported formats: {supported}"
            )

        logger.info(
            f"Loading '{file_path.name}' using "
            f"{extractor.__class__.__name__}"
        )

        started = perf_counter()
        try:
            documents = extractor.extract(file_path)
        except ExtractionError:
            raise
        except UnicodeError as exc:
            raise ExtractionError("The text file could not be decoded. Save it as UTF-8 or UTF-16 with a byte-order mark.") from exc
        except ModuleNotFoundError as exc:
            raise ExtractionError(f"The {suffix.upper()} extractor could not load a dependency. Check the packages installed in the backend virtual environment.") from exc
        except Exception as exc:
            raise ExtractionError(f"Could not read the {suffix.upper()} document. Check that it is valid and not password-protected.") from exc
        documents = [doc for doc in documents if any(char.isalnum() for char in doc.page_content)]
        if not documents:
            raise ExtractionError("The document contains no readable text.")
        logger.info("extraction_complete documents={} characters={} seconds={:.3f}",
                    len(documents), sum(len(doc.page_content) for doc in documents), perf_counter() - started)

        logger.success(
            f"Loaded {len(documents)} document(s) from "
            f"'{file_path.name}'."
        )

        return documents

    def _get_extractor(self, suffix: str):
        """Load optional extractors only when their file type is requested."""
        if suffix not in SUPPORTED_SUFFIXES:
            return None

        extractor = self._extractors.get(suffix)
        if extractor is not None:
            return extractor

        if suffix == ".pdf":
            from app.ingestion.extractors.pdf_extractor import PDFExtractor

            extractor = PDFExtractor()
        elif suffix in {".txt", ".md"}:
            from app.ingestion.extractors.text_extractor import TextExtractor

            extractor = TextExtractor()
        elif suffix in {".docx", ".pptx"}:
            from app.ingestion.extractors.office_extractor import OfficeExtractor

            extractor = OfficeExtractor()
        elif suffix in {".csv", ".xlsx"}:
            from app.ingestion.extractors.tabular_extractor import TabularExtractor

            extractor = TabularExtractor()
        else:
            return None

        self._extractors[suffix] = extractor
        return extractor

    @staticmethod
    def _validate(file_path: Path) -> None:
        if not file_path.exists():
            raise FileNotFoundError(
                f"File not found: {file_path}"
            )

        if not file_path.is_file():
            raise ValueError(
                f"{file_path} is not a valid file."
            )
