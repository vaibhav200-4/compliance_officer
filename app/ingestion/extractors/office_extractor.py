from pathlib import Path

from langchain_core.documents import Document


class OfficeExtractor:

    def extract(self, file_path: Path):

        suffix = file_path.suffix.lower()

        if suffix == ".docx":
            from docx import Document as DocxDocument
            from docx.table import Table
            from docx.text.paragraph import Paragraph

            doc = DocxDocument(file_path)
            sections = []
            headings = []
            content = []

            def flush():
                if content:
                    sections.append(Document(page_content="\n\n".join(content), metadata={
                        "source": file_path.name, "section": " / ".join(title for _, title in headings),
                    }))
                    content.clear()

            for block in doc.iter_inner_content():
                if isinstance(block, Paragraph) and block.text.strip():
                    style = block.style.style_id if block.style else ""
                    if style.startswith("Heading") and style[7:].isdigit():
                        flush()
                        level = int(style[7:])
                        headings = [(n, title) for n, title in headings if n < level]
                        headings.append((level, block.text))
                    content.append(block.text)
                elif isinstance(block, Table):
                    content.append("\n".join(" | ".join(cell.text for cell in row.cells) for row in block.rows))
            flush()
            return sections

        elif suffix == ".pptx":
            from pptx import Presentation

            prs = Presentation(file_path)

            slides = []

            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        slides.append(shape.text)
                    elif shape.has_table:
                        slides.extend(" | ".join(cell.text for cell in row.cells) for row in shape.table.rows)

            text = "\n".join(slides)

        else:
            raise ValueError("Unsupported Office document.")

        return [
            Document(
                page_content=text,
                metadata={
                    "source": file_path.name,
                    "page": 1,
                },
            )
        ]
