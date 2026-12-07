"""Read and chunk a ZIP archive or an extracted text corpus."""

import csv
import io
import json
import re
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "raw"
DEFAULT_INDEX = ROOT / "index_store" / "corpus.zip"

SUPPORT_FILE = re.compile(
    r"metadata|manifest|readme|question|queries|answer|evaluation|license|\.ds_store",
    re.IGNORECASE,
)


def read_members(source):
    if source.is_dir():
        for path in sorted(source.rglob("*")):
            if path.is_file() and not path.is_symlink():
                yield path.relative_to(source).as_posix(), path.read_bytes()
    elif source.is_file() and source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            for entry in sorted(archive.infolist(), key=lambda item: item.filename):
                if not entry.is_dir():
                    yield entry.filename.replace("\\", "/"), archive.read(entry)
    else:
        raise ValueError(f"Corpus path must be a directory or a ZIP file: {source}")


def decode_text(raw):
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def metadata_rows(payload, filename=""):
    if isinstance(payload, list):
        for item in payload:
            yield from metadata_rows(item)
    elif isinstance(payload, dict):
        fields = {str(key).strip().casefold().replace(" ", "_"): value for key, value in payload.items()}
        record_fields = {"file", "filename", "file_name", "path", "document", "document_id", "doc_id", "id"}
        if record_fields.intersection(fields) or filename:
            yield {**fields, "filename": fields.get("filename") or filename}
        else:
            for key, value in payload.items():
                name = key if Path(key).suffix.lower() in {".txt", ".md"} else ""
                yield from metadata_rows(value, name)


def first_value(row, *fields):
    return next(
        (str(row[field]).strip() for field in fields if isinstance(row.get(field), (str, int)) and str(row[field]).strip()),
        "",
    )


def load_metadata(members):
    metadata = {}
    for name, raw in members:
        path = PurePosixPath(name)
        if not re.search(r"metadata|manifest", path.stem, re.IGNORECASE):
            continue
        if path.suffix.lower() == ".json":
            rows = metadata_rows(json.loads(decode_text(raw)))
        elif path.suffix.lower() in {".csv", ".tsv"}:
            delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
            rows = csv.DictReader(io.StringIO(decode_text(raw)), delimiter=delimiter)
        else:
            continue
        for row in rows:
            row = {str(key).strip().casefold().replace(" ", "_"): value for key, value in row.items()}
            for field in ("filename", "file_name", "file", "path", "document", "document_id", "doc_id", "id"):
                value = first_value(row, field)
                if value:
                    key = PurePosixPath(value.replace("\\", "/")).name.casefold()
                    metadata[key] = row
    return metadata


def source_url(value):
    parsed = urlparse(value)
    return value if parsed.scheme in {"http", "https"} and parsed.netloc else ""


def load_documents(source):
    if source.is_dir():
        archives = sorted(source.glob("*.zip"))
        has_text = any(
            path.suffix.lower() in {".txt", ".md"} and not SUPPORT_FILE.search(path.stem)
            for path in source.rglob("*") if path.is_file()
        )
        if len(archives) == 1 and not has_text:
            source = archives[0]
    members = [
        (name, raw)
        for name, raw in read_members(source)
        if not any(part.startswith(".") or part == "__MACOSX" for part in PurePosixPath(name).parts)
    ]
    metadata = load_metadata(members)
    for name, raw in members:
        path = PurePosixPath(name)
        if path.suffix.lower() not in {".txt", ".md"} or SUPPORT_FILE.search(path.stem):
            continue

        original = decode_text(raw)
        lines = [re.sub(r"[^\S\r\n]+", " ", line).strip() for line in original.splitlines()]
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        if not body:
            continue

        record = metadata.get(path.name.casefold()) or metadata.get(path.stem.casefold(), {})
        inline_source = re.search(
            r"^(?:source(?: url)?|url)\s*:\s*(.+)$", "\n".join(lines[:15]), re.IGNORECASE | re.MULTILINE
        )
        source_label = first_value(record, "source", "publisher", "publication")
        inline_value = inline_source.group(1).strip() if inline_source else ""
        url = next(
            (valid for value in (first_value(record, "source_url", "url", "link"), source_label, inline_value)
             if (valid := source_url(value))),
            "",
        )
        yield {
            "document": name,
            "title": first_value(record, "title", "document_title") or path.name,
            "source": source_label or inline_value or name,
            "source_url": url,
            "text": body,
        }


def build_chunks(documents, chunk_size, overlap):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    if not 0 <= overlap < chunk_size:
        raise ValueError("Choose 0 <= overlap < chunk size.")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        add_start_index=True,
    )
    for document in documents:
        info = {key: value for key, value in document.items() if key != "text"}
        for number, part in enumerate(splitter.create_documents([document["text"]]), start=1):
            yield {
                **info,
                "chunk_id": f'{document["document"]}#{number}',
                "start_char": part.metadata["start_index"],
                "text": part.page_content,
            }
