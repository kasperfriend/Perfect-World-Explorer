#!/usr/bin/env python3
"""Mechanical wgpu 30 / glam 0.34 migration pass. Safe to run repeatedly."""
from pathlib import Path
import re

ROOT = Path("src")


def matching_brace(source: str, opening: int) -> int:
    depth = 1
    i = opening + 1
    state = "code"
    block_depth = 0
    while i < len(source):
        ch = source[i]
        nxt = source[i + 1] if i + 1 < len(source) else ""
        if state == "line":
            if ch == "\n":
                state = "code"
            i += 1
            continue
        if state == "block":
            if ch == "/" and nxt == "*":
                block_depth += 1
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                i += 2
                if block_depth == 0:
                    state = "code"
            else:
                i += 1
            continue
        if state == "string":
            if ch == "\\":
                i += 2
            elif ch == '"':
                state = "code"
                i += 1
            else:
                i += 1
            continue
        if state == "raw":
            if ch == '"':
                hashes = raw_hashes
                if source.startswith("#" * hashes, i + 1):
                    i += 1 + hashes
                    state = "code"
                else:
                    i += 1
            else:
                i += 1
            continue
        if ch == "/" and nxt == "/":
            state = "line"
            i += 2
            continue
        if ch == "/" and nxt == "*":
            state = "block"
            block_depth = 1
            i += 2
            continue
        # Rust raw strings: r#"..."#, br#"..."#, and any hash count.
        raw_match = re.match(r'(?:b)?r(#+)?\"', source[i:])
        if raw_match:
            raw_hashes = len(raw_match.group(1) or "")
            i += len(raw_match.group(0))
            state = "raw"
            continue
        if ch == '"':
            state = "string"
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def map_structs(source: str, type_name: str, transform):
    pattern = re.compile(r"\bwgpu::" + re.escape(type_name) + r"\s*\{")
    matches = list(pattern.finditer(source))
    for match in reversed(matches):
        opening = source.find("{", match.start(), match.end())
        closing = matching_brace(source, opening)
        if closing < 0:
            continue
        body = source[opening + 1:closing]
        changed = transform(body)
        if changed != body:
            source = source[:opening + 1] + changed + source[closing:]
    return source


def add_field(body: str, field: str, value: str) -> str:
    lines = body.splitlines()
    top_indent = None
    for line in lines:
        match = re.match(r"([ \t]+)[A-Za-z_]\w*\s*:", line)
        if match:
            top_indent = match.group(1)
            break
    if top_indent is not None and re.search(
        r"(?m)^" + re.escape(top_indent) + re.escape(field) + r"\s*:", body
    ):
        return body
    default_match = re.search(r"(?m)^([ \t]*)\.\.Default::default\(\)", body)
    if default_match:
        insertion = default_match.start()
        default_indent = default_match.group(1)
        return body[:insertion] + default_indent + field + ": " + value + ",\n" + body[insertion:]
    indent = top_indent or "    "
    trimmed = body.rstrip()
    suffix = body[len(trimmed):]
    return trimmed + "\n" + indent + field + ": " + value + "," + suffix

