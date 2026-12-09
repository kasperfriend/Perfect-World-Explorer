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
    if re.search(r"\b" + re.escape(field) + r"\s*:", body):
        return body
    lines = body.splitlines()
    indent = "    "
    for line in lines:
        match = re.match(r"(\s+)\w", line)
        if match:
            indent = match.group(1)
            break
    default_match = re.search(r"(?m)^(\\s*)\\.\\.Default::default\\(\\)", body)
    if default_match:
        insertion = default_match.start()
        default_indent = default_match.group(1)
        return body[:insertion] + default_indent + field + ": " + value + ",\\n" + body[insertion:]
    trimmed = body.rstrip()
    suffix = body[len(trimmed):]
    return trimmed + "\\n" + indent + field + ": " + value + "," + suffix


def migrate_text(source: str) -> str:
    # Renamed copy/poll APIs.
    source = source.replace("wgpu::ImageCopyTexture", "wgpu::TexelCopyTextureInfo")
    source = source.replace("wgpu::ImageCopyBuffer", "wgpu::TexelCopyBufferInfo")
    source = source.replace("wgpu::ImageDataLayout", "wgpu::TexelCopyBufferLayout")
    source = source.replace("wgpu::Maintain::Wait", "wgpu::PollType::Wait { submission_index: None, timeout: None }")
    source = source.replace("wgpu::Maintain::Poll", "wgpu::PollType::Poll")
    source = re.sub(r"(\.poll\(wgpu::PollType::Wait\s*\{[^}]+\}\))\s*;", r"\1.unwrap();", source)
    source = re.sub(r"\.get_mapped_range\(\)(?!\.expect)", '.get_mapped_range().expect("mapped buffer range")', source)

    # Features and glam camera helpers.
    source = source.replace("wgpu::Features::MULTI_DRAW_INDIRECT", "wgpu::Features::empty()")
    source = source.replace("Mat4::look_to_rh(", "glam::camera::rh::view::look_to_mat4(")
    source = source.replace("Mat4::look_at_rh(", "glam::camera::rh::view::look_at_mat4(")
    source = source.replace("Mat4::perspective_rh(", "glam::camera::rh::proj::directx::perspective(")
    source = source.replace("Mat4::orthographic_rh(", "glam::camera::rh::proj::directx::orthographic(")

    # Sampler filter types differ for mipmaps.
    source = re.sub(r"(mag_filter|min_filter):\s*wgpu::MipmapFilterMode::", r"\1: wgpu::FilterMode::", source)
    source = re.sub(r"(mipmap_filter:\s*)wgpu::FilterMode::", r"\1wgpu::MipmapFilterMode::", source)

    # Shader entry points and optional depth state.
    source = re.sub(r'entry_point:\s*"([^"]+)"', r'entry_point: Some("\1")', source)
    source = re.sub(r"entry_point:\s*([A-Za-z_]\w*)\s*,", r"entry_point: Some(\1),", source)
    source = re.sub(r"depth_write_enabled:\s*(true|false)\s*,", r"depth_write_enabled: Some(\1),", source)
    source = re.sub(r"depth_compare:\s*(wgpu::CompareFunction::\w+)\s*,", r"depth_compare: Some(\1),", source)

    # Descriptor fields. Each edit is scoped to its owning struct to avoid
    # putting pipeline fields inside nested vertex/operations descriptors.
    def pipeline_layout(body):
        body = body.replace("push_constant_ranges: &[],", "immediate_size: 0,")
        body = re.sub(
            r"bind_group_layouts:\s*&\[([^\]]*)\]",
            lambda m: "bind_group_layouts: &[" + re.sub(r"(?<!Some\()&([A-Za-z_]\w*)", r"Some(&\1)", m.group(1)) + "]",
            body,
        )
        return body

    source = map_structs(source, "PipelineLayoutDescriptor", pipeline_layout)
    source = map_structs(source, "VertexState", lambda b: add_field(b, "compilation_options", "Default::default()"))
    source = map_structs(source, "FragmentState", lambda b: add_field(b, "compilation_options", "Default::default()"))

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

    def device_descriptor(body):
        body = add_field(body, "experimental_features", "wgpu::ExperimentalFeatures::disabled()")
        body = add_field(body, "memory_hints", "wgpu::MemoryHints::Performance")
        body = add_field(body, "trace", "wgpu::Trace::Off")
        return body

    source = map_structs(source, "DeviceDescriptor", device_descriptor)
    source = map_structs(source, "RequestAdapterOptions", lambda b: add_field(b, "apply_limit_buckets", "false"))
    source = map_structs(source, "TextureViewDescriptor", lambda b: add_field(b, "usage", "None"))

    # The second request_device argument (trace path) was removed.
    source = re.sub(
        r"(\.request_device\s*\(\s*&?wgpu::DeviceDescriptor\s*\{[\s\S]*?\})\s*,\s*None(\s*\))",
        r"\1\2",
        source,
    )

    # InstanceDescriptor no longer implements Default.
    source = map_structs(
        source,
        "InstanceDescriptor",
        lambda b: b.replace("..Default::default()", "..wgpu::InstanceDescriptor::new_without_display_handle()"),
    )

    # VertexState.buffers is now a slice of optional layouts.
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

    # egui 0.38 renames.
    source = source.replace("egui::ComboBox::from_id_source", "egui::ComboBox::from_id_salt")
    source = source.replace("egui::ScrollArea::id_source", "egui::ScrollArea::id_salt")
    source = source.replace(".id_source(", ".id_salt(")
    source = source.replace("egui::Frame::none()", "egui::Frame::NONE")
    source = source.replace(".close_menu()", ".close()")
    source = source.replace(".raw_scroll_delta", ".smooth_scroll_delta")
    source = source.replace(".wants_pointer_input()", ".egui_wants_pointer_input()")
    source = source.replace("egui::Image::rounding(", "egui::Image::corner_radius(")

    # Removed environment helper functions.
    source = source.replace("wgpu::util::backend_bits_from_env()", "wgpu::Backends::from_env()")
    source = source.replace("wgpu::util::power_preference_from_env()", "wgpu::PowerPreference::from_env()")
    return source


changed = []
for file in ROOT.rglob("*.rs"):
    original = file.read_text(encoding="utf-8")
    migrated = migrate_text(original)
    if migrated != original:
        file.write_text(migrated, encoding="utf-8")
        changed.append(str(file))

print(f"Updated {len(changed)} Rust files")
for name in changed:
    print(name)
