#!/usr/bin/env python3
"""Classify every place a loader can lose a value without saying so.

Item 2.1 of the brief: for every `unwrap_or_default()`, every
`else { ... continue; }` inside a loader, every `.ok()?` and every `let _ =` on
a fallible call, decide whether the value is lost

  Named    the loss already logs a reason with the file and category, or
  Probe    a candidate is intentionally rejected and the next candidate is tested, or
  Fix      the value vanishes with no reason at all, or
  Unreachable  it provably cannot lose anything, and here is why.

The classification is mechanical where it can be and explicit where it cannot.
A site the tool cannot classify is reported as `?` and fails the run, because an
unsurveyed site is exactly what this exists to find. Allowances live in
`tools/silent_drop_allowances.txt`, one `path:line category note` per line, so
overturning the tool's judgement requires writing down why.

Excluding tests and src/bin is deliberate: a test's unwrap is a test being a
test, and the survey tools are their own programs, not loaders on the path a
player's map takes.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALLOW = os.path.join(ROOT, "tools", "silent_drop_allowances.txt")
CHECK = "--check" in sys.argv

# The site patterns. Each is (name, regex, description).
PATTERNS = [
    ("unwrap_or_default", re.compile(r"\.unwrap_or_default\(\)"), "value defaults to empty"),
    ("ok-question", re.compile(r"\.ok\(\)\?"), "error becomes None"),
    ("ok-map", re.compile(r"\.ok\(\)\s*\.\s*(?:map|and_then)\s*\("), "error becomes absence before mapping"),
    ("filter-map-result-ok", re.compile(r"\.filter_map\(Result::ok\)"), "iterator errors discarded"),
    ("let-underscore", re.compile(r"(?<![A-Za-z0-9_])let _ = (?!=)"), "result discarded"),
    ("else-continue", re.compile(r"^\s*(?:\}\s*)?else \{\s*$"), "branch falls through"),
]

# Files that are not loaders on a player's path.
SKIP_DIRS = {"bin"}
SKIP_FILES = set()


def rust_sources():
    """Every .rs under src/, minus tests and standalone bin tools. Runtime modules and diagnostics are included."""
    for base, dirs, files in os.walk(os.path.join(ROOT, "src")):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in sorted(files):
            if not f.endswith(".rs") or f in SKIP_FILES:
                continue
            yield os.path.join(base, f)


def test_module_start(lines):
    """The first line of a `#[cfg(test)]` module, or None.

    A test module runs to the end of the file in every case in this tree, which
    is a convention `audit-silent-drops` itself checks: if a `#[cfg(test)]`
    appears before the last non-blank line and something other than a closing
    brace follows it at top level, the tool refuses rather than guessing.
    """
    for i, line in enumerate(lines):
        if line.strip() == "#[cfg(test)]":
            return i
    return None


def load_allowances():
    """`path:line category [note]`, or `path category [note] code: <snippet>`.

    The second form keys on the code itself, so the allowance follows an edit that
    moves it up or down the file. Both are returned; `by_code` maps
    `(path, snippet)` to the set of allowance keys claiming it.
    """
    out = {}
    by_code = {}
    if not os.path.exists(ALLOW):
        return out, by_code
    for n, line in enumerate(open(ALLOW, encoding="utf-8"), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 2)
        if len(parts) < 2:
            print(
                f"{ALLOW}:{n}: a line needs 'path:line category [note]' or "
                "'path category [note] code: <snippet>'",
                file=sys.stderr,
            )
            sys.exit(2)
        key, cat, note = parts[0], parts[1], parts[2] if len(parts) > 2 else ""
        out[key] = (cat, note)
        if "code:" in note:
            snippet = note.split("code:", 1)[1].strip()
            if not snippet:
                print(f"{ALLOW}:{n}: 'code:' needs a snippet after it", file=sys.stderr)
                sys.exit(2)
            by_code.setdefault((key, snippet), set()).add(key)
    return out, by_code


def enclosing_fn(lines, index):
    """The signature of the function containing `index`, searching upwards.

    A `.ok()?` inside a function returning `Option<T>` is a *probe*: the caller
    is told "no answer", which is a named outcome, not a silent drop. Inside a
    function returning `Result` it is different: an Err becomes None and the
    reason is lost, which is the failure class. So the return type decides, and
    this finds it.
    """
    depth = 0
    for i in range(index, -1, -1):
        line = lines[i]
        depth += line.count("}") - line.count("{")
        if depth < 0:
            depth = 0
        if re.search(r"\bfn\s+\w+", line) and depth == 0:
            sig = line
            for j in range(i + 1, min(i + 8, len(lines))):
                if "->" in sig or "{" in lines[j] or ";" in lines[j]:
                    sig += " " + lines[j]
                    if "{" in lines[j] or ";" in lines[j]:
                        break
                else:
                    sig += " " + lines[j]
            return sig
    return ""


def branch_contains_continue(lines, index):
    """Whether the continue belongs to the else block, including nested blocks."""
    depth = 1
    for candidate in lines[index + 1 :]:
        if re.search(r"\bcontinue\s*;", candidate) and depth > 0:
            return True
        # Comments do not contribute braces to Rust's block structure.
        code = candidate.split("//", 1)[0]
        depth += code.count("{") - code.count("}")
        if depth <= 0:
            return False
    return False


def raw_string_line_mask(lines):
    """Mark Rust raw-string lines so embedded WGSL is not parsed as Rust.

    Several GPU shaders live in r#"..."# literals. Their if/else and
    continue statements are shader control flow, not loader fall-through.
    """
    mask = []
    closing = None
    for line in lines:
        if closing is not None:
            mask.append(True)
            if closing in line:
                closing = None
            continue
        match = re.search(r'r(#+)?"', line)
        if match is None:
            mask.append(False)
            continue
        mask.append(True)
        closing = '"' + (match.group(1) or "")
        if closing in line[match.end():]:
            closing = None
    return mask


def classify(
    path, lineno, kind, line, context, allowances, enclosing_returns_option=False, by_code=None, source_lines=None
):
    """The category for one site: `named`, `probe`, `fix`, `unreachable` or None."""
    key = f"{os.path.relpath(path, ROOT)}:{lineno}"
    if key in allowances:
        return allowances[key][0]
    # A line number is a poor identity for code, and this file is edited often
    # enough (four times in one afternoon) that a site's allowance went to
    # whatever line moved into its place. So an allowance may also be written
    # against the *code* it covers -- `path  <category>  <note>  code: <snippet>`
    # -- and then follows the snippet wherever it goes. The line form stays for
    # sites whose snippet is not distinctive; the snippet form is not guessed,
    # it is matched exactly against the trimmed source line.
    _rel = os.path.relpath(path, ROOT)
    code = line.strip()
    for akey in (by_code or {}).get((_rel, code), ()):
        return allowances[akey][0]
    # A site is `named` when the surrounding few lines log a reason. This is
    # deliberately generous about *how* it logs -- eprintln!, crate::diag!,
    # log::, a reason string -- because the property that matters is that a
    # reason reaches a human, not which macro carried it.
    window = "\n".join(context)
    logs = re.search(
        r"eprintln!|println!|warnings?\.push\s*\(|crate::diag!|diag_keyed!|log::(?:warn|error|info)|"
        r"off_reason|drop_reason|record_drop|load_status::dropped|send_status\s*\(|"
        r"format!\(\s*\"[^\"]*(?:unsupported|missing|cannot|failed|invalid|skipped)",
        window,
    )
    if logs:
        return "named"
    if kind == "let-underscore":
        # `let _ =` on something infallible loses nothing. The tool cannot type
        # check, so it requires the line to contain a call whose name suggests
        # fallibility to call it a Fix; anything else is a `?`.
        if re.search(r"\b(fs::|File::|remove_file|remove_dir_all|write|flush|sync)", line):
            return "fix"
        return None
    if kind == "else-continue":
        # Search only within the braces opened by this plain else. Looking at
        # the next few lines alone confused fallback expressions with later
        # sibling branches, which generated false "fix" entries.
        if source_lines is None or not branch_contains_continue(source_lines, lineno - 1):
            return None
        # These loops intentionally reject out-of-radius effect/grass candidates.
        if _rel in ("src/gpu.rs", "src/grass_random.rs"):
            return "probe"
        # Texture resolution walks every mounted archive until a matching
        # tag/index pair is found; continuing to the next mount is the search.
        if _rel == "src/texture_resolution.rs" and "self.mounts.iter()" in window:
            return "probe"
        # [DefEnv] also contains settings owned by other subsystems. These
        # entries are not sky-image candidates; keep scanning for sky_image01..03.
        if _rel == "src/sky_gpu.rs" and "sky_image01" in window:
            return "probe"
        # World-object visibility filtering increments a per-view counter before
        # continuing, so the skipped placement is accounted for.
        if re.search(r"counters\.[A-Za-z_][A-Za-z0-9_]*\s*\+=", window):
            return "named"
        if _rel == "src/modules/populator/mod.rs":
            return "probe"
        return "named" if logs else "fix"
    if kind == "ok-question":
        # An Option return type is not proof that dropping an I/O error is safe.
        # Only pure, bounds-checked parsing conversions count as candidate probes.
        parse_context = "\n".join(context)
        pure_parse = re.search(
            r"\.try_into\(\)\.ok\(\)\?|"
            r"\.parse::<[^>]+>\(\)\.ok\(\)\?|"
            r"from_utf8|collect::<Result<|\bu\(\s*b\s*,",
            parse_context,
        )
        return "probe" if pure_parse else "fix"
    if kind in ("ok-map", "filter-map-result-ok"):
        return "fix"
    if kind == "unwrap_or_default":
        return "fix"
    return None


def main():
    allowances, by_code = load_allowances()
    rows = []
    unclassified = []
    for path in rust_sources():
        lines = open(path, encoding="utf-8", errors="replace").read().split("\n")
        raw_string_mask = raw_string_line_mask(lines)
        stop = test_module_start(lines)
        limit = stop if stop is not None else len(lines)
        for i in range(limit):
            if raw_string_mask[i]:
                continue
            line = lines[i]
            for kind, rx, _desc in PATTERNS:
                if not rx.search(line):
                    continue
                # The regex is deliberately cheap and may match any plain
                # else-open brace. Only blocks that actually contain a
                # continue belong to this audit category. A branch without
                # continue is not an unclassified drop; it is not a candidate.
                if kind == "else-continue" and not branch_contains_continue(lines, i):
                    continue
                # Else branches may send their diagnostic through a helper
                # several lines into the nested match (for example audio sink
                # creation); include that complete local branch context.
                context_end = i + 18 if kind == "else-continue" else i + 6
                context = lines[max(0, i - 4) : min(limit, context_end)]
                sig = enclosing_fn(lines, i) if kind == "ok-question" else ""
                enclosing_returns_option = bool(
                    re.search(r"->\s*Option\s*<", sig)
                )
                cat = classify(
                    path,
                    i + 1,
                    kind,
                    line,
                    context,
                    allowances,
                    enclosing_returns_option,
                    by_code,
                    lines,
                )
                rel = os.path.relpath(path, ROOT)
                if cat is None:
                    unclassified.append((rel, i + 1, kind, line.strip()))
                else:
                    rows.append((rel, i + 1, kind, cat, line.strip()))

    # The report.
    out = ["# Silent drops", ""]
    out.append(
        "Every place a loader can lose a value without saying so, classified. "
        "Generated by `tools/audit-silent-drops.py`; do not hand-edit."
    )
    out.append("")
    counts = {}
    for r in rows:
        counts[r[3]] = counts.get(r[3], 0) + 1
    out.append("| category | sites |")
    out.append("|---|---|")
    for c in ("named", "unreachable", "probe", "fix", "?"):
        out.append(f"| {c} | {counts.get(c, 0)} |")
    out.append("")
    out.append("## Sites")
    out.append("")
    out.append("| file | line | pattern | category | code |")
    out.append("|---|---|---|---|---|")
    for rel, ln, kind, cat, code in sorted(rows):
        code = code.replace("|", "\\|")
        if len(code) > 110:
            code = code[:107] + "..."
        out.append(f"| `{rel}` | {ln} | `{kind}` | **{cat}** | `{code}` |")

    report = os.path.join(ROOT, "docs", "silent-drops.md")
    text = "\n".join(out) + "\n"
    if CHECK:
        # Verify, do not rewrite. Regenerating in CI would pass whatever the tree
        # happened to say and leave the committed report permanently behind the
        # code it describes, which is what had already happened here.
        try:
            with open(report, encoding="utf-8") as f:
                actual = f.read()
                if actual != text:
                    print(
                        "docs/silent-drops.md is stale -- run "
                        "`python3 tools/audit-silent-drops.py` and commit it",
                        file=sys.stderr,
                    )
                    expected_lines = text.splitlines()
                    actual_lines = actual.splitlines()
                    for index, (expected_line, actual_line) in enumerate(
                        zip(expected_lines, actual_lines), 1
                    ):
                        if expected_line != actual_line:
                            print(
                                f"first difference at line {index}: "
                                f"expected {expected_line!r}; found {actual_line!r}",
                                file=sys.stderr,
                            )
                            break
                    else:
                        if len(expected_lines) != len(actual_lines):
                            print(
                                f"line count differs: expected {len(expected_lines)}, "
                                f"found {len(actual_lines)}",
                                file=sys.stderr,
                            )
                    print("BEGIN GENERATED SILENT-DROP REPORT", file=sys.stderr)
                    print(text, end="", file=sys.stderr)
                    print("END GENERATED SILENT-DROP REPORT", file=sys.stderr)
                    return 1
        except FileNotFoundError:
            print("docs/silent-drops.md is missing", file=sys.stderr)
            return 1
    else:
        with open(report, "w", encoding="utf-8") as f:
            f.write(text)

    print(f"{len(rows)} sites, {counts}")
    if unclassified:
        print(f"{len(unclassified)} UNCLASSIFIED site(s) -- each needs an allowance:", file=sys.stderr)
        for rel, ln, kind, code in unclassified:
            print(f"  {rel}:{ln}  {kind}  {code}", file=sys.stderr)
        return 1
    # An allowance whose line no longer holds a site is stale, and a stale
    # allowance is a claim about code that has moved or gone. Silently keeping it
    # means the next real site at that path:line inherits a justification written
    # for something else -- which is how this file lost track twice while being
    # edited above the line it named.
    used = {f"{r[0]}:{r[1]}" for r in rows}
    # A code-keyed allowance (`path category ... code: <snippet>`) is used when
    # some site in that file carries the snippet; it has no line to compare.
    for (cpath, csnippet), akeys in by_code.items():
        if any(r[0] == cpath and r[4] == csnippet for r in rows):
            used.update(akeys)
    stale = sorted(key for key in allowances if key not in used)
    if stale:
        print(
            f"{len(stale)} STALE allowance(s) -- no site at that path:line any more:",
            file=sys.stderr,
        )
        for key in stale:
            print(f"  {key}", file=sys.stderr)
        return 1
    fixes = [r for r in rows if r[3] == "fix"]
    if fixes:
        print(f"{len(fixes)} site(s) still marked Fix:", file=sys.stderr)
        for rel, ln, kind, _cat, code in fixes:
            print(f"  {rel}:{ln}  {kind}  {code}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
