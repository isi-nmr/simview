"""Expand the local C preprocessor directives in saved TopSpin pulse programs."""

import json
from pathlib import Path
import re
import shlex
import subprocess
from tempfile import TemporaryDirectory


DIRECTIVE = re.compile(r"^[ \t]*(?:#|%:|\?\?=)\s*([A-Za-z_]\w*)(.*)$")
INCLUDE = re.compile(r'\s*(?:"([^"\n]+)"|<([^>\n]+)>)\s*')
SOURCE_TOKEN = re.compile(r'''"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|(/\*.*?\*/|//[^\n]*|;[^\n]*)''', re.S)
QUOTED_RELATION_LINE = re.compile(
    r'^[ \t]*"(?:[^"\\\n]|\\[^\n]|\\?\n(?![ \t]*(?:#|"[^;\s])))*"[ \t]*(?:;[^\n]*)?$', re.M,
)
INCLUDE_WARNING = "__SIMVIEW_MISSING_HEADER__"
MACRO_DEFINITION = re.compile(r"[A-Za-z_]\w*(?:=[^\r\n]*)?")


def join_topspin_relations(text):
    """Splice quoted relations while retaining their opening line and the following line numbers."""
    def join(match):
        relation = match[0]
        # Older stock sources also wrap relations without a backslash and can
        # split identifiers, so retain the characters on either side as-is.
        return re.sub(r"\\?\n", "", relation) + "\n" * relation.count("\n")

    return QUOTED_RELATION_LINE.sub(join, text)


def logical_lines(text):
    """Keep the original line count through comment removal and line splicing."""
    lines, lengths = [], []
    pending = ""
    count = 0
    for line in text.splitlines():
        count += 1
        trimmed = line.rstrip(" \t")
        if trimmed.endswith("\\"):
            pending += trimmed[:-1]
            continue
        lines.append(pending + line)
        lengths.append(count)
        pending, count = "", 0
    if count:
        lines.append(pending)
        lengths.append(count)
    if not lines:
        return []
    stripped = SOURCE_TOKEN.sub(
        lambda match: re.sub(r"[^\n]", " ", match[0]) if match[1] else match[0], "\n".join(lines))
    return list(zip(stripped.split("\n"), lengths, strict=True))


def saved_macro_definitions(options):
    """Keep the saved zg macro definitions while ignoring other acquisition options."""
    arguments = iter(shlex.split(options))
    definitions = []
    for argument in arguments:
        if argument.startswith("-D"):
            definition = argument[2:] or next(arguments, "")
            if MACRO_DEFINITION.fullmatch(definition):
                definitions.append(f"-D{definition}")
    return definitions


def preprocess_saved_topspin(source, text, include_directories=(), zg_options=""):
    """Return expanded text and any headers missing from the saved source set."""
    text = join_topspin_relations(text)
    try:
        definitions = saved_macro_definitions(zg_options)
    except ValueError as error:
        return text, (f"Saved TopSpin source was left unexpanded. Invalid ZGOPTNS. {error}",)
    lines = logical_lines(text)
    if not definitions and not any(DIRECTIVE.match(line) for line, _ in lines):
        return text, ()
    source = source.resolve()
    roots = tuple(dict.fromkeys(Path(path).resolve() for path in include_directories))
    allowed = (source.parent, *roots)
    staged = {}
    source_bytes = 0

    def find_header(name, quoted, including):
        relative = Path(name)
        if relative.is_absolute():
            return None
        directories = (including.parent, *roots) if quoted else roots
        for directory in directories:
            path = (directory / relative).resolve()
            if any(path.is_relative_to(root) for root in allowed) and path.is_file():
                return path
        return None

    def stage(original, entries=None):
        nonlocal source_bytes
        if original in staged:
            return staged[original]
        if len(staged) >= 512:
            raise ValueError("Too many local pulse-program includes")
        name = f"source-{len(staged)}.ppg"
        staged[original] = name
        byte_count = original.stat().st_size
        source_bytes += byte_count
        if source_bytes > 16 * 1024 * 1024:
            raise ValueError("The pulse-program sources exceed the preview size limit")
        if entries is None:
            entries = logical_lines(join_topspin_relations(original.read_text(encoding="utf-8", errors="replace")))
        output = [f'#line 1 {json.dumps(str(original), ensure_ascii=False)}']
        for line, count in entries:
            directive = DIRECTIVE.match(line)
            if directive and directive[1] in {"include", "include_next", "import", "embed"}:
                target = INCLUDE.fullmatch(directive[2])
                include_name = (target[1] or target[2]) if target else directive[2].strip()
                header = find_header(include_name, bool(target[1]), original) if target and directive[1] == "include" else None
                line = (f'#include "{stage(header)}"' if header else
                        f"#warning {INCLUDE_WARNING} {json.dumps(include_name, ensure_ascii=False)}")
            output.extend((line, *("" for _ in range(count - 1))))
        (directory / name).write_text("\n".join(output) + "\n", encoding="utf-8")
        return name

    try:
        with TemporaryDirectory(prefix="simview-topspin-") as temporary:
            directory = Path(temporary)
            entry = stage(source, lines)
            result = subprocess.run(
                ["cpp", "-undef", "-nostdinc", *definitions, "-x", "c", entry], cwd=directory,
                capture_output=True, text=True, errors="replace", timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        return text, (f"Saved TopSpin source was left unexpanded. {error}",)
    if result.returncode:
        error = next((line.split("error:", 1)[-1].strip() for line in result.stderr.splitlines() if "error:" in line),
                     "The local C preprocessor returned an error.")
        return text, (f"Saved TopSpin source was left unexpanded. {error}",)
    missing = dict.fromkeys(match[1] for line in result.stderr.splitlines()
                            if (match := re.search(rf'{INCLUDE_WARNING}\s+("(?:\\.|[^"\\])*")', line)))
    notes = tuple(f"Saved TopSpin header unavailable: {json.loads(name)}" for name in missing)
    return result.stdout, notes
