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
    raw_hashes = 0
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
                if source.startswith("#" * raw_hashes, i + 1):
                    i += 1 + raw_hashes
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
    default_pattern = r"(?m)^(" + re.escape(top_indent or "    ") + r")\.\.Default::default\(\)"
    default_match = re.search(default_pattern, body)
    if default_match:
        insertion = default_match.start()
        default_indent = default_match.group(1)
        prefix = body[:insertion].rstrip()
        if prefix and not prefix.endswith(","):
            prefix += ","
        return prefix + "\n" + default_indent + field + ": " + value + ",\n" + body[insertion:]
    indent = top_indent or "    "
    trimmed = body.rstrip()
    if trimmed and not trimmed.endswith(","):
        trimmed += ","
    suffix = body[len(body.rstrip()):]
    return trimmed + "\n" + indent + field + ": " + value + "," + suffix


def migrate_text(source: str) -> str:
    source = source.replace("wgpu::ImageCopyTexture", "wgpu::TexelCopyTextureInfo")
    source = source.replace("wgpu::ImageCopyBuffer", "wgpu::TexelCopyBufferInfo")
    source = source.replace("wgpu::ImageDataLayout", "wgpu::TexelCopyBufferLayout")
    source = source.replace("wgpu::Maintain::Wait", "wgpu::PollType::Wait { submission_index: None, timeout: None }")
    source = source.replace("wgpu::Maintain::Poll", "wgpu::PollType::Poll")
    source = re.sub(r"(\.poll\(wgpu::PollType::Wait\s*\{[^}]+\}\))\s*;", r"\1.unwrap();", source)
    source = re.sub(
        r"\.get_mapped_range(_mut)?\(\)(?!\s*\.expect)",
        r'.get_mapped_range\1().expect("mapped buffer range")',
        source,
    )
    source = source.replace("wgpu::Features::MULTI_DRAW_INDIRECT", "wgpu::Features::empty()")
    source = source.replace("wgpu::FilterMode::LinearLinear", "wgpu::FilterMode::Linear")

    source = source.replace("Mat4::look_to_rh(", "::glam::camera::rh::view::look_to_mat4(")
    source = source.replace("Mat4::look_at_rh(", "::glam::camera::rh::view::look_at_mat4(")
    source = source.replace("Mat4::perspective_rh(", "::glam::camera::rh::proj::directx::perspective(")
    source = source.replace("Mat4::orthographic_rh(", "::glam::camera::rh::proj::directx::orthographic(")
    source = source.replace("Mat4::perspective_infinite_reverse_rh(", "::glam::camera::rh::proj::directx::perspective_infinite_reverse(")
    source = source.replace("glam::glam::camera::", "::glam::camera::")
    source = re.sub(r"(?<!:)glam::camera::", "::glam::camera::", source)

    source = re.sub(r"(mag_filter|min_filter):\s*wgpu::MipmapFilterMode::", r"\1: wgpu::FilterMode::", source)
    source = re.sub(r"(mipmap_filter:\s*)wgpu::FilterMode::", r"\1wgpu::MipmapFilterMode::", source)
    source = re.sub(r'entry_point:\s*"([^"]+)"', r'entry_point: Some("\1")', source)
    source = re.sub(r"entry_point:\s*([A-Za-z_]\w*)\s*,", r"entry_point: Some(\1),", source)
    source = re.sub(r"depth_write_enabled:\s*(true|false|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*,", r"depth_write_enabled: Some(\1),", source)
    source = re.sub(r"depth_compare:\s*(wgpu::CompareFunction::\w+|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*,", r"depth_compare: Some(\1),", source)

    # Remove earlier misplaced copies of default fields. Re-add them only
    # inside their correct owning structs below.
    removable = [
        r"cache:\s*None",
        r"depth_slice:\s*None",
        r"multiview_mask:\s*None",
        r"compilation_options:\s*Default::default\(\)",
        r"usage:\s*None",
        r"apply_limit_buckets:\s*false",
        r"experimental_features:\s*wgpu::ExperimentalFeatures::disabled\(\)",
        r"memory_hints:\s*wgpu::MemoryHints::Performance",
        r"trace:\s*wgpu::Trace::Off",
    ]
    for field_pattern in removable:
        source = re.sub(r"(?m)^[ \t]*" + field_pattern + r",[ \t]*\n", "", source)

    def pipeline_layout(body):
        body = body.replace("push_constant_ranges: &[],", "immediate_size: 0,")
        body = re.sub(
            r"bind_group_layouts:\s*&\[([^\]]*)\]",
            lambda m: "bind_group_layouts: &[" + re.sub(r"(?<!Some\()&([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)", r"Some(&\1)", m.group(1)) + "]",
            body,
        )
        return body

    source = map_structs(source, "PipelineLayoutDescriptor", pipeline_layout)
    source = map_structs(source, "VertexState", lambda b: re.sub(r"(?m)^(\s*)entry_point,\s*$", r"\1entry_point: Some(entry_point),", add_field(b, "compilation_options", "Default::default()")))
    source = map_structs(source, "FragmentState", lambda b: re.sub(r"(?m)^(\s*)entry_point,\s*$", r"\1entry_point: Some(entry_point),", add_field(b, "compilation_options", "Default::default()")))

    def compute_pipeline(body):
        body = add_field(body, "compilation_options", "Default::default()")
        body = add_field(body, "cache", "None")
        return body

    def render_pipeline(body):
        body = body.replace("multiview: None,", "multiview_mask: None,")
        body = add_field(body, "multiview_mask", "None")
        body = add_field(body, "cache", "None")
        return body

    source = map_structs(source, "ComputePipelineDescriptor", compute_pipeline)
    source = map_structs(source, "RenderPipelineDescriptor", render_pipeline)
    source = map_structs(source, "RenderPassColorAttachment", lambda b: add_field(b, "depth_slice", "None"))
    source = map_structs(source, "RenderPassDescriptor", lambda b: add_field(b, "multiview_mask", "None"))
    source = map_structs(source, "RenderBundleEncoderDescriptor", lambda b: add_field(b, "multiview", "None"))

    def device_descriptor(body):
        body = add_field(body, "experimental_features", "wgpu::ExperimentalFeatures::disabled()")
        body = add_field(body, "memory_hints", "wgpu::MemoryHints::Performance")
        body = add_field(body, "trace", "wgpu::Trace::Off")
        return body

    source = map_structs(source, "DeviceDescriptor", device_descriptor)
    source = map_structs(source, "RequestAdapterOptions", lambda b: add_field(b, "apply_limit_buckets", "false"))
    source = map_structs(source, "TextureViewDescriptor", lambda b: add_field(b, "usage", "None"))

    source = re.sub(
        r"(\.request_device\s*\(\s*&?wgpu::DeviceDescriptor\s*\{[\s\S]*?\})\s*,\s*None,?(\s*\))",
        r"\1\2",
        source,
    )
    source = re.sub(
        r"(\.request_device\s*\(\s*&?[A-Za-z_]\w*)\s*,\s*None,?(\s*\))",
        r"\1\2",
        source,
    )
    source = re.sub(r"let Some\((\w+)\) = (pollster::block_on\([^\n]*request_adapter\([^\n]*\)\))", r"let Ok(\1) = \2", source)
    source = re.sub(r"(let|if let) Some\((\w+)\)(\s*=\s*pollster::block_on\([\s\S]{0,250}?request_adapter\()", r"\1 Ok(\2)\3", source)
    source = re.sub(r"Some\((&[A-Za-z_]\w*)\)\.([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)", r"Some(\1.\2)", source)
    source = map_structs(
        source,
        "InstanceDescriptor",
        lambda b: b.replace("..Default::default()", "..wgpu::InstanceDescriptor::new_without_display_handle()"),
    )

    pattern = re.compile(r"\bwgpu::VertexBufferLayout\s*\{")
    matches = list(pattern.finditer(source))
    for match in reversed(matches):
        opening = source.find("{", match.start(), match.end())
        closing = matching_brace(source, opening)
        if closing < 0:
            continue
        prefix = source[max(0, match.start() - 8):match.start()]
        if "Some(" not in prefix:
            source = source[:match.start()] + "Some(" + source[match.start():closing + 1] + ")" + source[closing + 1:]

    source = source.replace("wgpu::util::backend_bits_from_env()", "wgpu::Backends::from_env()")
    source = source.replace("wgpu::util::power_preference_from_env()", "wgpu::PowerPreference::from_env()")
    source = source.replace("egui::ComboBox::from_id_source", "egui::ComboBox::from_id_salt")
    source = source.replace("egui::ScrollArea::id_source", "egui::ScrollArea::id_salt")
    source = source.replace(".id_source(", ".id_salt(")
    source = source.replace("egui::Frame::none()", "egui::Frame::NONE")
    source = source.replace(".close_menu()", ".close()")
    source = source.replace(".raw_scroll_delta", ".smooth_scroll_delta")
    source = source.replace(".wants_pointer_input()", ".egui_wants_pointer_input()")
    source = source.replace("egui::Image::rounding(", "egui::Image::corner_radius(")
    return source


changed = []
for file in ROOT.rglob("*.rs"):
    original = file.read_text(encoding="utf-8")
    migrated = migrate_text(original)
    # Repeated runs must leave exactly one error check on fallible views.
    migrated = re.sub(
        r'(\.get_mapped_range(?:_mut)?\(\))(?:\s*\.expect\("mapped buffer range"\))+',
        r'\1.expect("mapped buffer range")',
        migrated,
    )

    # These confirmed readback probes expose BufferView directly rather than a
    # fallible mapped-range result.
    if file.as_posix() in {
        "src/bin/hiz-gpu-check.rs",
        "src/bin/tree-authored-mip-gpu-check.rs",
        "src/bin/tree-lod-gpu-check.rs",
        "src/smaa_gpu.rs",
        "src/bin/phase5-sky-transition-gpu-check.rs",
        "src/bin/tree-gpu-mip-check.rs",
    }:
        migrated = re.sub(
            r'(\.get_mapped_range(?:_mut)?\(\))(?:\s*\.expect\("mapped buffer range"\))+',
            r"\1",
            migrated,
        )

    if migrated != original:
        file.write_text(migrated, encoding="utf-8")
        changed.append(str(file))

print(f"Updated {len(changed)} Rust files")
for name in changed:
    print(name)
