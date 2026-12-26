"""File chunking strategies: tree-sitter, asm, and fallback line-based."""
from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from agent._tokens import count_tokens_approx as _count_tokens_approx
from agent.security import tree_read

logger = logging.getLogger(__name__)
_warned_missing_grammar: set[str] = set()

if TYPE_CHECKING:
    from agent.config import RAGConfig

LANGUAGE_MAP = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".kt": "kotlin",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".asm": "asm",
    ".s": "asm",
    ".sh": "bash",
    ".bash": "bash",
}

TREE_SITTER_LANG = {
    "python": "python",
    "javascript": "javascript",
    "typescript": "typescript",
    "kotlin": "kotlin",
    "c": "c",
    "cpp": "cpp",
    "rust": "rust",
    "go": "go",
    "java": "java",
    "bash": "bash",
}

CHUNK_NODE_TYPES = {
    "python": ["function_definition", "class_definition", "decorated_definition"],
    "javascript": ["function_declaration", "function_expression", "arrow_function", "class_declaration"],
    "typescript": ["function_declaration", "function_expression", "arrow_function", "class_declaration"],
    "kotlin": ["function_declaration", "class_declaration", "object_declaration"],
    "c": ["function_definition"],
    "cpp": ["function_definition", "class_specifier"],
    "rust": ["function_item", "impl_item", "struct_item", "enum_item"],
    "go": ["function_declaration", "method_declaration", "type_declaration"],
    "java": ["method_declaration", "class_declaration", "interface_declaration"],
    "bash": ["function_definition"],
}

_parser_cache: dict = {}

# Grammars shipped in the optional `lang` extra; the rest are hard dependencies.
_OPTIONAL_GRAMMARS = frozenset(
    {"javascript", "typescript", "rust", "go", "java", "kotlin"}
)


# Bump when chunk text for an unchanged file changes: `agent index --update`
# then re-chunks files stored by an older version.
CHUNKER_VERSION = 2


def _chunk_id(path: str, where: int | str) -> str:
    return hashlib.sha256(f"{path}:{where}".encode()).hexdigest()[:16]


def _get_parser(language: str):
    if language in _parser_cache:
        return _parser_cache[language]
    try:
        from tree_sitter import Language, Parser
        mod_map = {
            "python": "tree_sitter_python",
            "javascript": "tree_sitter_javascript",
            "typescript": "tree_sitter_typescript",
            "c": "tree_sitter_c",
            "cpp": "tree_sitter_cpp",
            "rust": "tree_sitter_rust",
            "go": "tree_sitter_go",
            "java": "tree_sitter_java",
            "kotlin": "tree_sitter_kotlin",
            "bash": "tree_sitter_bash",
        }
        mod_name = mod_map.get(language)
        if not mod_name:
            _parser_cache[language] = None
            return None
        import importlib
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            # Silent fallback to line-based chunks would hide a degraded index,
            # so say once per language what is missing and how to fix it.
            if language not in _warned_missing_grammar:
                _warned_missing_grammar.add(language)
                extra = " (pip install 'local-code-agent[lang]')" if language in _OPTIONAL_GRAMMARS else ""
                logger.warning(
                    "tree-sitter grammar %s not installed%s — falling back to "
                    "line-based chunking for %s files",
                    mod_name, extra, language,
                )
            _parser_cache[language] = None
            return None
        lang = Language(mod.language())
        parser = Parser(lang)
        _parser_cache[language] = parser
        return parser
    except Exception:
        _parser_cache[language] = None
        return None


def _extract_name(node, language: str) -> str | None:
    for child in node.children:
        if child.type in ("identifier", "name", "type_identifier"):
            return child.text.decode("utf-8", errors="replace")
    if node.type == "decorated_definition":
        definition = node.child_by_field_name("definition")
        if definition is not None:
            return _extract_name(definition, language)
    return None


def _numbered(content: str) -> list[tuple[int, str]]:
    """(line number, line with its newline). Splits on newlines only, as
    tree-sitter does: str.splitlines also breaks on form feeds and U+2028,
    which shifted every later line number."""
    lines = content.split("\n")
    last = lines.pop()
    out = [(i, line + "\n") for i, line in enumerate(lines, 1)]
    if last:
        out.append((len(lines) + 1, last))
    return out


def _pieces(lines: list[tuple[int, str]], cfg: "RAGConfig",
            keep_small: bool = False) -> list[tuple[int, int, str]]:
    """Cut numbered lines into consecutive (start, end, text) pieces of at most
    ``chunk_max_tokens``, losing none: a piece ends at a line boundary, a single
    longer line is cut inside, and a tail under ``chunk_min_tokens`` joins the
    piece before it. Lines that make up less than the minimum altogether give
    nothing unless *keep_small*.
    """
    limit = max(cfg.chunk_max_tokens * 4, 1)
    out: list[tuple[int, int, str]] = []
    buf: list[tuple[int, str]] = []
    size = 0

    def flush() -> None:
        nonlocal buf, size
        if buf:
            out.append((buf[0][0], buf[-1][0], "".join(t for _, t in buf)))
        buf, size = [], 0

    for no, line in lines:
        if size + len(line) > limit:
            flush()
        while len(line) > limit:
            out.append((no, no, line[:limit]))
            line = line[limit:]
        if line:
            buf.append((no, line))
            size += len(line)
    if out and size // 4 < cfg.chunk_min_tokens and buf:
        start, _, text = out[-1]
        out[-1] = (start, buf[-1][0], text + "".join(t for _, t in buf))
    elif size // 4 >= cfg.chunk_min_tokens or keep_small:
        flush()
    return [p for p in out if p[2].strip()]


def _parse_with_tree_sitter(content: str, language: str, path: str, cfg: "RAGConfig") -> list[dict]:
    parser = _get_parser(language)
    if parser is None:
        return _fallback_chunks(content, path, language, cfg)

    # Node offsets are byte offsets, so text is cut from the bytes.
    data = content.encode("utf-8", errors="replace")
    root = parser.parse(data).root_node

    target_types = set(CHUNK_NODE_TYPES.get(language, []))
    chunks: list[dict] = []
    big_classes: list[tuple] = []  # (node, chunk)
    chunked_spans: dict[str, list[tuple[int, int]]] = {}  # parent chunk id ("" = none) -> lines
    lines = _numbered(content)

    def add(node, node_type: str, start: int, end: int, text: str, parent: str | None,
            part: int = 0) -> dict:
        chunk = {
            "id": _chunk_id(path, f"{node.start_byte}+{part}" if part else node.start_byte),
            "path": path,
            "language": language,
            "node_type": node_type,
            "name": _extract_name(node, language),
            "start_line": start,
            "end_line": end,
            "content": text,
            "parent_chunk_id": parent,
        }
        chunks.append(chunk)
        return chunk

    # Iterative DFS to avoid Python recursion limits on deeply nested ASTs.
    # Stack carries (node, depth, parent_chunk_id) so methods know their class.
    stack = [(root, 0, None)]
    while stack:
        node, depth, parent_chunk_id = stack.pop()
        if node.type in target_types and depth <= 2:
            text = data[node.start_byte:node.end_byte].decode("utf-8", errors="replace")
            token_count = _count_tokens_approx(text)
            if token_count < cfg.chunk_min_tokens:
                continue
            first, last = node.start_point[0] + 1, node.end_point[0] + 1
            is_class = "class" in node.type
            node_type = node.type + "_header" if is_class else node.type
            if token_count <= cfg.chunk_max_tokens:
                chunk = add(node, node_type, first, last, text, parent_chunk_id)
            elif is_class:
                # Text is filled in below, once it is known which methods got
                # chunks of their own.
                chunk = add(node, node_type, first, last, "", parent_chunk_id)
                big_classes.append((node, chunk))
            else:
                numbered = [(first + n - 1, t) for n, t in _numbered(text)]
                chunk = None
                for part, (s, e, piece) in enumerate(_pieces(numbered, cfg)):
                    made = add(node, node_type, s, e, piece, parent_chunk_id, part)
                    chunk = chunk or made
            chunked_spans.setdefault(parent_chunk_id or "", []).append((first, last))
            if is_class:
                method_children = []
                # Body nodes (block/class_body) contain methods as grandchildren
                _body_types = {"block", "body", "class_body", "declaration_list"}
                for child in node.children:
                    if child.type in target_types:
                        method_children.append(child)
                    elif child.type in _body_types:
                        for grandchild in child.children:
                            if grandchild.type in target_types:
                                method_children.append(grandchild)
                # Methods belong to this class chunk
                for child in reversed(method_children):
                    stack.append((child, depth + 1, chunk["id"]))
        else:
            for child in reversed(node.children):
                stack.append((child, depth, parent_chunk_id))

    # A class too big for one chunk: its own lines plus the first line of every
    # method that has a chunk. The bodies are in those chunks.
    for node, chunk in big_classes:
        inside: set[int] = set()
        for first, last in chunked_spans.get(chunk["id"], ()):
            inside.update(range(first + 1, last + 1))
        own = [(n, t) for n, t in lines[chunk["start_line"] - 1:chunk["end_line"]] if n not in inside]
        for part, (s, e, piece) in enumerate(_pieces(own, cfg, keep_small=True)):
            if part == 0:
                chunk.update(start_line=s, end_line=e, content=piece)
            else:
                add(node, chunk["node_type"], s, e, piece, chunk["parent_chunk_id"], part)

    covered: set[int] = set()
    for first, last in chunked_spans.get("", ()):
        covered.update(range(first, last + 1))

    # What is left is gathered across the functions in between, so an import or
    # a constant standing alone is not dropped for being small. start_line and
    # end_line then span those functions too.
    rest = [(n, t) for n, t in lines if n not in covered]
    for part, (s, e, piece) in enumerate(_pieces(rest, cfg)):
        chunks.append({
            "id": _chunk_id(path, f"top:{s}+{part}"),
            "path": path,
            "language": language,
            "node_type": "top_level",
            "name": None,
            "start_line": s,
            "end_line": e,
            "content": piece,
        })

    return chunks


def _line_chunks(blocks: list[list[tuple[int, str]]], path: str, language: str,
                 node_type: str, cfg: "RAGConfig") -> list[dict]:
    chunks: list[dict] = []
    for block in blocks:
        for s, e, piece in _pieces(block, cfg):
            chunks.append({
                "id": _chunk_id(path, f"line:{s}+{len(chunks)}"),
                "path": path,
                "language": language,
                "node_type": node_type,
                "name": None,
                "start_line": s,
                "end_line": e,
                "content": piece,
            })
    return chunks


_ASM_LABEL = re.compile(r"^\s*\w+:")


def _asm_chunks(content: str, path: str, cfg: "RAGConfig") -> list[dict]:
    """Line-based chunking for assembly files using label boundaries.

    A chunk ends before a label or a blank line, once it is big enough: smaller
    blocks are joined with what follows instead of being dropped.
    """
    blocks: list[list[tuple[int, str]]] = [[]]
    size = 0
    for no, line in _numbered(content):
        if size // 4 >= cfg.chunk_min_tokens and (_ASM_LABEL.match(line) or not line.strip()):
            blocks.append([])
            size = 0
        blocks[-1].append((no, line))
        size += len(line)
    if size // 4 < cfg.chunk_min_tokens and len(blocks) > 1:
        tail = blocks.pop()
        blocks[-1] += tail
    return _line_chunks(blocks, path, "asm", "procedure", cfg)


def _fallback_chunks(content: str, path: str, language: str, cfg: "RAGConfig") -> list[dict]:
    return _line_chunks([_numbered(content)], path, language, "chunk", cfg)


# Extensions that are always binary/generated — never worth sniffing.
BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".svgz", ".bmp",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
    ".zip", ".gz", ".bz2", ".xz", ".zst", ".tar", ".7z", ".rar", ".jar",
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".odt",
    ".so", ".o", ".a", ".dll", ".dylib", ".exe", ".bin", ".elf", ".ko",
    ".pyc", ".pyo", ".class", ".wasm",
    ".db", ".sqlite", ".sqlite3", ".db-shm", ".db-wal",
    ".mp3", ".mp4", ".mkv", ".avi", ".wav", ".ogg", ".flac", ".webm",
    ".pt", ".pth", ".onnx", ".gguf", ".safetensors", ".npy", ".npz",
    ".lock",  # lockfiles are generated noise (poetry.lock, Cargo.lock, ...)
}

# Default byte cap for generic text files (code files have no such cap).
TEXT_MAX_BYTES = 256 * 1024


def is_text_candidate(path: str | Path, max_bytes: int = TEXT_MAX_BYTES) -> bool:
    """True if *path* is a non-code file worth indexing as plain text.

    Covers docs/configs/templates with any (or no) extension: .md, .toml,
    .example, .template, Makefile, Dockerfile, ... Rejects known-binary
    extensions, empty/oversized files, and anything with NUL bytes in the
    first 8 KB (binary sniff — same heuristic as grep/ripgrep).
    """
    p = Path(path)
    ext = p.suffix.lower()
    if ext in LANGUAGE_MAP or ext in BINARY_EXTENSIONS:
        return False
    if p.name.startswith("."):  # dotfiles: .env, .gitignore — skip (secret-adjacent / noise)
        return False
    try:
        size = p.stat().st_size
        if size == 0 or size > max_bytes:
            return False
        with tree_read.open_file(p) as fh:
            head = fh.read(8192)
    except OSError:
        return False
    return b"\x00" not in head


def chunk_file(path: str, cfg: "RAGConfig") -> list[dict]:
    p = Path(path)
    ext = p.suffix.lower()
    language = LANGUAGE_MAP.get(ext)
    if not language:
        if getattr(cfg, "index_text_files", True) and is_text_candidate(
            p, getattr(cfg, "text_max_bytes", TEXT_MAX_BYTES)
        ):
            language = "text"
        else:
            return []

    try:
        content = tree_read.read_text(p)
    except OSError:
        return []

    if not content.strip():
        return []

    try:
        if language == "asm":
            chunks = _asm_chunks(content, path, cfg)
        elif TREE_SITTER_LANG.get(language):
            chunks = _parse_with_tree_sitter(content, TREE_SITTER_LANG[language], path, cfg)
        else:
            chunks = _fallback_chunks(content, path, language, cfg)
    except RecursionError:
        chunks = _fallback_chunks(content, path, language, cfg)

    if not chunks:
        lines = content.splitlines()
        chunks = [{
            "id": _chunk_id(path, 0),
            "path": path,
            "language": language,
            "node_type": "file",
            "name": p.name,
            "start_line": 1,
            "end_line": len(lines),
            "content": content,
        }]

    return chunks
