from pathlib import Path

import pandas as pd

from langchain_core.documents import Document


class TabularExtractor:

    def extract(self, file_path: Path):

        suffix = file_path.suffix.lower()

        if suffix == ".csv":
            df = pd.read_csv(file_path)

        else:
            sheets = pd.read_excel(file_path, sheet_name=None)
            return [Document(page_content=frame.to_markdown(index=False),
                             metadata={"source": file_path.name, "section": name})
                    for name, frame in sheets.items() if not frame.empty]

        text = df.to_markdown(index=False)

        return [
            Document(
                page_content=text,
                metadata={
                    "source": file_path.name,
                    "page": 1,
                },
            )
        ]
