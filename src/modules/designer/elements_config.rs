//! Config-driven elements.data reader for revisions with a DataTranslator schema.
//!
//! The compact schema data in elements_layouts.tsv is derived from the
//! Apache-2.0 DataTranslator configuration files. The reader is independently
//! implemented for the fields Walker consumes.

use ahash::AHashMap as HashMap;

use super::elements_layout::{skip_talk_proc, FieldValue, ParsedTables, Record};

#[derive(Clone, Copy)]
enum TableKind {
    HeaderControl,
    Fixed,
    Special20,
    Special100,
    Conversation,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReadMode {
    CountOnly,
    SizedLists,
    MppcLists,
}

#[derive(Clone, Copy)]
enum FieldKind {
    Int,
    Float,
    WString,
    GbkString,
    Bytes,
}

struct Field {
    name: String,
    offset: usize,
    size: usize,
    kind: FieldKind,
}

struct Table {
    index: usize,
    name: String,
    skip_bytes: usize,
    record_size: usize,
    kind: TableKind,
    fields: Vec<Field>,
}

struct Layout {
    version: u32,
    variant: String,
    conversation_index: usize,
    table_count: usize,
    read_mode: ReadMode,
    tables: Vec<Table>,
}

pub(crate) fn has_bundled_layout(version: u32) -> bool {
    layouts_for(version)
        .map(|layouts| !layouts.is_empty())
        .unwrap_or(false)
}

/// Probe the self-describing list directory used by newer SizedLists exports.
/// Table IDs are unique but not required to be monotonic: some real clients
/// reorder blocks. No record fields are decoded or inferred here.
fn probe_self_describing_sized_lists(bytes: &[u8], version: u32) -> Result<String, String> {
    validate_probe_header(bytes, version)?;
    let mut offset = skip_header_control(bytes, 4, ReadMode::SizedLists)?;
    let mut table_ids = std::collections::BTreeSet::<u32>::new();
    let mut rows = 0usize;
    let mut empty_tables = 0usize;
    let mut controls = 0usize;

    while offset < bytes.len() {
        if table_ids.len() + controls >= MAX_TABLE_BLOCKS {
            return Err(format!(
                "self-describing SizedLists exceeds the {MAX_TABLE_BLOCKS}-block safety limit"
            ));
        }
        if let Ok(end) = skip_talk_proc(bytes, offset) {
            if end == bytes.len() {
                let first = table_ids
                    .first()
                    .copied()
                    .ok_or("SizedLists stream contains TALK_PROC but no list blocks")?;
                let last = table_ids
                    .last()
                    .copied()
                    .ok_or("SizedLists stream contains TALK_PROC but no list blocks")?;
                let missing = (first..=last)
                    .filter(|id| !table_ids.contains(id))
                    .map(|id| id.to_string())
                    .collect::<Vec<_>>();
                let missing_summary = if missing.is_empty() {
                    "none".to_owned()
                } else {
                    missing.join(",")
                };
                let talk_entries = read_u32(bytes, offset)?;
                return Ok(format!(
                    "structure-only self-describing SizedLists framing PASSED: {version} contains {} unique list blocks, {rows} rows, {empty_tables} empty lists, IDs {first}..{last} (missing {missing_summary}), {controls} interleaved exporter control blocks; TALK_PROC entries={talk_entries}, {} bytes; exact EOF. Catalogue fields and class/item IDs are NOT validated or enabled by this result.",
                    table_ids.len(),
                    end - offset
                ));
            }
        }

        let tag = read_u32(bytes, offset)?;
        if tag == 0xab76_89dd || tag == 0xee35_679f {
            let end = skip_variable_block(bytes, offset, tag == 0xab76_89dd)?;
            if end <= offset {
                return Err(format!(
                    "exporter control block at {offset} did not advance"
                ));
            }
            offset = end;
            controls += 1;
            continue;
        }

        let count_offset = advance(bytes, offset, 1, 4)?;
        let stride_offset = advance(bytes, count_offset, 1, 4)?;
        let count = read_u32(bytes, count_offset)? as usize;
        let stride = read_u32(bytes, stride_offset)? as usize;
        if tag == 0
            || tag > 65_535
            || count > MAX_TABLE_ROWS
            || stride > MAX_RECORD_SIZE
            || (count > 0 && stride == 0)
            || (count == 0 && stride != 0 && stride > MAX_RECORD_SIZE)
        {
            return Err(format!(
                "invalid self-describing SizedLists block at offset {offset}: id={tag}, count={count}, stride={stride}"
            ));
        }
        if !table_ids.insert(tag) {
            return Err(format!(
                "duplicate self-describing SizedLists table id {tag} at offset {offset}"
            ));
        }
        let payload_start = advance(bytes, stride_offset, 1, 4)?;
        let end = advance(bytes, payload_start, count, stride)
            .map_err(|error| format!("sized list id {tag} at {offset}: {error}"))?;
        rows = rows
            .checked_add(count)
            .ok_or("self-describing SizedLists row count overflow")?;
        if count == 0 {
            empty_tables += 1;
        }
        offset = end;
    }

    Err(format!(
        "self-describing SizedLists stream ended at EOF without a TALK_PROC terminator ({} list blocks)",
        table_ids.len()
    ))
}

fn count_exporter_segments(bytes: &[u8], mut offset: usize) -> Result<usize, String> {
    let mut count = 0usize;
    for _ in 0..4 {
        let tag = match read_u32(bytes, offset) {
            Ok(tag) => tag,
            Err(_) => break,
        };
        if tag != 0xab76_89dd && tag != 0xee35_679f {
            break;
        }
        let end = skip_variable_block(bytes, offset, tag == 0xab76_89dd)?;
        if end <= offset {
            return Err(format!(
                "exporter control block at {offset} did not advance"
            ));
        }
        offset = end;
        count += 1;
    }
    Ok(count)
}

/// Probe MPPC list directory framing without decompressing any row payload.
/// Every six-byte index entry is checked and its packed-size sum must exactly
/// equal the following payload length. Field mappings are never consulted.
fn probe_self_describing_mppc_lists(bytes: &[u8], version: u32) -> Result<String, String> {
    validate_probe_header(bytes, version)?;
    let header_payload_length = read_u32(bytes, 8)? as usize;
    let exporter_start = advance(bytes, 4, 1, 8)?;
    let exporter_start = advance(bytes, exporter_start, header_payload_length, 1)?;
    let initial_controls = count_exporter_segments(bytes, exporter_start)?;
    let mut offset = skip_header_control(bytes, 4, ReadMode::MppcLists)?;
    let mut tables = 0usize;
    let mut rows = 0usize;
    let mut empty_tables = 0usize;
    let mut packed_bytes = 0usize;
    let mut controls = 0usize;

    while offset < bytes.len() {
        if tables + controls >= MAX_TABLE_BLOCKS {
            return Err(format!(
                "self-describing MPPC stream exceeds the {MAX_TABLE_BLOCKS}-block safety limit"
            ));
        }
        if let Ok(end) = skip_talk_proc(bytes, offset) {
            if end == bytes.len() {
                let talk_entries = read_u32(bytes, offset)?;
                return Ok(format!(
                    "structure-only self-describing MPPC framing PASSED: {version} contains {tables} list blocks, {rows} indexed rows, {empty_tables} empty lists, {packed_bytes} packed payload bytes; {initial_controls} header exporter controls and {controls} interleaved controls; TALK_PROC entries={talk_entries}, {} bytes; exact EOF. MPPC rows were NOT decompressed and catalogue fields/class IDs are NOT validated or enabled by this result.",
                    end - offset
                ));
            }
        }

        let tag = read_u32(bytes, offset)?;
        if tag == 0xab76_89dd || tag == 0xee35_679f {
            let end = skip_variable_block(bytes, offset, tag == 0xab76_89dd)?;
            if end <= offset {
                return Err(format!(
                    "MPPC exporter control block at {offset} did not advance"
                ));
            }
            offset = end;
            controls += 1;
            continue;
        }

        let count = tag as usize;
        if count > MAX_TABLE_ROWS {
            return Err(format!(
                "MPPC list at offset {offset} has unreasonable row count {count}"
            ));
        }
        let index_start = advance(bytes, offset, 1, 4)?;
        if count == 0 {
            offset = index_start;
            tables += 1;
            empty_tables += 1;
            continue;
        }

        let index_end = advance(bytes, index_start, count, 6)
            .map_err(|error| format!("MPPC index at {offset}: {error}"))?;
        let declared_bytes = read_u32(bytes, index_end)? as usize;
        let payload_start = advance(bytes, index_end, 1, 4)?;
        let payload_end = advance(bytes, payload_start, declared_bytes, 1)
            .map_err(|error| format!("MPPC payload at {offset}: {error}"))?;

        let mut indexed_bytes = 0usize;
        for row in 0..count {
            let entry = index_start + row * 6;
            let packed_size = u16::from_le_bytes(
                bytes[entry + 4..entry + 6]
                    .try_into()
                    .map_err(|_| format!("truncated MPPC index at {entry}"))?,
            ) as usize;
            if packed_size == 0 {
                return Err(format!(
                    "MPPC list at offset {offset}, row {row} has a zero packed size"
                ));
            }
            indexed_bytes = indexed_bytes
                .checked_add(packed_size)
                .ok_or("MPPC packed-size total overflow")?;
            if indexed_bytes > declared_bytes {
                return Err(format!(
                    "MPPC list at offset {offset} index exceeds its {declared_bytes}-byte payload"
                ));
            }
        }
        if indexed_bytes != declared_bytes {
            return Err(format!(
                "MPPC list at offset {offset} index sums to {indexed_bytes} bytes, payload declares {declared_bytes}"
            ));
        }

        rows = rows.checked_add(count).ok_or("MPPC row count overflow")?;
        packed_bytes = packed_bytes
            .checked_add(declared_bytes)
            .ok_or("MPPC payload total overflow")?;
        tables += 1;
        offset = payload_end;
    }

    Err(format!(
        "self-describing MPPC stream ended at EOF without a TALK_PROC terminator ({tables} list blocks)"
    ))
}

fn validate_probe_header(bytes: &[u8], version: u32) -> Result<(), String> {
    if bytes.len() < 4 {
        return Err("elements.data is shorter than its four-byte header".to_owned());
    }
    let header = read_u32(bytes, 0)?;
    if header >> 16 != 0x3000 || header & 0xffff != version {
        return Err(format!(
            "header 0x{header:08x} does not identify elements.data v{version}"
        ));
    }
    Ok(())
}

/// Select the native self-describing directory probe for an unsupported
/// revision. This never substitutes another client's table order or decodes
/// guessed record fields; success requires its own list/index stream and the
/// terminal TALK_PROC to consume the file exactly.
pub(crate) fn structural_probe(bytes: &[u8], version: u32) -> String {
    let result = match version {
        340 => probe_self_describing_sized_lists(bytes, version),
        531 => probe_self_describing_mppc_lists(bytes, version),
        _ => return format!("no structural probe is configured for elements.data v{version}"),
    };
    match result {
        Ok(report) => report,
        Err(error) => format!(
            "structure-only probe did not verify elements.data v{version}: {error}. Catalogue fields and class/item IDs remain disabled."
        ),
    }
}
pub(crate) fn parse_tables(bytes: &[u8], version: u32) -> Result<ParsedTables, String> {
    let layouts = layouts_for(version)?;
    if layouts.is_empty() {
        return Err(format!("no bundled elements.data schema for v{version}"));
    }

    let mut successes: Vec<(usize, String, ParsedTables)> = Vec::new();
    let mut failures = Vec::new();
    for layout in &layouts {
        match parse_with_layout(bytes, layout) {
            Ok(parsed) => {
                // Some revision IDs have both a complete DataTranslator
                // layout and an older names-only layout. Both can reach EOF,
                // but only the former decodes the catalogue fields Walker
                // consumes. Prefer the candidate with the greatest explicit
                // field coverage; equal-coverage disagreements stay errors.
                let field_coverage = layout.tables.iter().map(|table| table.fields.len()).sum();
                successes.push((field_coverage, layout.variant.clone(), parsed));
            }
            Err(error) => failures.push(format!("{}: {error}", layout.variant)),
        }
    }

    match successes.len() {
        0 => Err(format!(
            "no configured layout matched elements.data v{version}: {}",
            failures.into_iter().take(3).collect::<Vec<_>>().join("; ")
        )),
        _ => {
            let best_coverage = successes
                .iter()
                .map(|(coverage, _, _)| *coverage)
                .max()
                .unwrap_or(0);
            let mut best = successes
                .into_iter()
                .filter(|(coverage, _, _)| *coverage == best_coverage)
                .collect::<Vec<_>>();
            if best.len() == 1 {
                Ok(best.remove(0).2)
            } else {
                let first = &best[0].2;
                if best.iter().skip(1).all(|(_, _, parsed)| parsed == first) {
                    Ok(best.remove(0).2)
                } else {
                    Err(format!(
                        "ambiguous configured layouts for elements.data v{version}: {}",
                        best.iter()
                            .map(|(_, variant, _)| variant.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ))
                }
            }
        }
    }
}

const DATASETS: &[&str] = &[
    include_str!("elements_layouts.tsv"),
    include_str!("elements_layouts_01.tsv"),
    include_str!("elements_layouts_02.tsv"),
    include_str!("elements_layouts_03.tsv"),
];

fn layouts_for(version: u32) -> Result<Vec<Layout>, String> {
    let mut layouts = Vec::new();

    for dataset in DATASETS {
        let mut current: Option<Layout> = None;
        for (line_number, line) in dataset.lines().enumerate() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split('|').collect();
            match parts.first().copied() {
                Some("V") => {
                    if let Some(layout) = current.take() {
                        finish_layout(layout, &mut layouts)?;
                    }
                    if !(parts.len() == 5 || parts.len() == 6) {
                        return Err(format!(
                            "bad layout header at schema line {}",
                            line_number + 1
                        ));
                    }
                    if parse_number::<u32>(parts[1], line_number)? != version {
                        continue;
                    }
                    let read_mode = match parts.get(5).copied().unwrap_or("C") {
                        "C" => ReadMode::CountOnly,
                        "S" => ReadMode::SizedLists,
                        "M" => ReadMode::MppcLists,
                        other => {
                            return Err(format!(
                                "unknown list encoding {other} at schema line {}",
                                line_number + 1
                            ))
                        }
                    };
                    current = Some(Layout {
                        version,
                        variant: parts[2].to_string(),
                        conversation_index: parse_number(parts[3], line_number)?,
                        table_count: parse_number(parts[4], line_number)?,
                        read_mode,
                        tables: Vec::new(),
                    });
                }
                Some("T") => {
                    let Some(layout) = current.as_mut() else {
                        continue;
                    };
                    if parts.len() != 8 || parts[2] != layout.variant {
                        return Err(format!("bad table row at schema line {}", line_number + 1));
                    }
                    let kind = match parts[7] {
                        "H" => TableKind::HeaderControl,
                        "F" => TableKind::Fixed,
                        "20" => TableKind::Special20,
                        "100" => TableKind::Special100,
                        "C" => TableKind::Conversation,
                        other => {
                            return Err(format!(
                                "unknown table kind {other} at schema line {}",
                                line_number + 1
                            ))
                        }
                    };
                    layout.tables.push(Table {
                        index: parse_number(parts[3], line_number)?,
                        name: parts[4].to_string(),
                        skip_bytes: parse_number(parts[5], line_number)?,
                        record_size: parse_number(parts[6], line_number)?,
                        kind,
                        fields: Vec::new(),
                    });
                }
                Some("F") => {
                    let Some(layout) = current.as_mut() else {
                        continue;
                    };
                    if parts.len() != 8 || parts[2] != layout.variant {
                        return Err(format!("bad field row at schema line {}", line_number + 1));
                    }
                    let index: usize = parse_number(parts[3], line_number)?;
                    let table = layout
                        .tables
                        .iter_mut()
                        .find(|table| table.index == index)
                        .ok_or_else(|| {
                            format!("field precedes table at schema line {}", line_number + 1)
                        })?;
                    let kind = match parts[7] {
                        "I" => FieldKind::Int,
                        "F" => FieldKind::Float,
                        "W" => FieldKind::WString,
                        "S" => FieldKind::GbkString,
                        "B" => FieldKind::Bytes,
                        other => {
                            return Err(format!(
                                "unknown field kind {other} at schema line {}",
                                line_number + 1
                            ))
                        }
                    };
                    table.fields.push(Field {
                        name: parts[4].to_string(),
                        offset: parse_number(parts[5], line_number)?,
                        size: parse_number(parts[6], line_number)?,
                        kind,
                    });
                }
                Some(other) => {
                    return Err(format!(
                        "unknown schema row {other} at line {}",
                        line_number + 1
                    ))
                }
                None => {}
            }
        }

        if let Some(layout) = current {
            finish_layout(layout, &mut layouts)?;
        }
    }
    Ok(layouts)
}

fn finish_layout(layout: Layout, layouts: &mut Vec<Layout>) -> Result<(), String> {
    if layout.tables.len() != layout.table_count {
        return Err(format!(
            "schema {} has {} tables, expected {}",
            layout.variant,
            layout.tables.len(),
            layout.table_count
        ));
    }
    if layout
        .tables
        .iter()
        .enumerate()
        .any(|(index, table)| table.index != index)
    {
        return Err(format!(
            "schema {} has non-sequential table indices",
            layout.variant
        ));
    }
    if layout.conversation_index >= layout.table_count {
        return Err(format!(
            "schema {} has invalid conversation table index",
            layout.variant
        ));
    }
    layouts.push(layout);
    Ok(())
}

fn parse_number<T: std::str::FromStr>(value: &str, line: usize) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("invalid number {value:?} at schema line {}", line + 1))
}

fn parse_with_layout(bytes: &[u8], layout: &Layout) -> Result<ParsedTables, String> {
    if bytes.len() < 4 {
        return Err("file is shorter than the four-byte header".to_string());
    }
    let header = read_u32(bytes, 0)?;
    if header >> 16 != 0x3000 || header & 0xffff != layout.version {
        return Err(format!(
            "header 0x{header:08x} does not identify v{}",
            layout.version
        ));
    }

    let mut offset = 4usize;
    let mut tables: HashMap<String, Vec<Record>> = HashMap::new();
    for table in &layout.tables {
        let context = format!("table {} ({})", table.index, table.name);
        offset = advance(bytes, offset, 1, table.skip_bytes)
            .map_err(|error| format!("{context} padding: {error}"))?;
        if layout.read_mode == ReadMode::SizedLists
            && !matches!(table.kind, TableKind::Special20 | TableKind::Special100)
        {
            // Sized-list exports can place opaque exporter segments between
            // table blocks, for example before the SKILLTOME tables. Special
            // blocks start with their own tag and are handled below.
            offset = skip_exporter_segments(bytes, offset)
                .map_err(|error| format!("{context} exporter segment: {error}"))?;
        }
        match table.kind {
            TableKind::HeaderControl => {
                offset = skip_header_control(bytes, offset, layout.read_mode)
                    .map_err(|error| format!("{context}: {error}"))?;
                offset = parse_list(
                    bytes,
                    offset,
                    table,
                    &context,
                    layout.read_mode,
                    &mut tables,
                )?;
            }
            TableKind::Conversation => {
                offset =
                    skip_talk_proc(bytes, offset).map_err(|error| format!("{context}: {error}"))?;
            }
            TableKind::Special20 => {
                offset = skip_variable_block(bytes, offset, true)
                    .map_err(|error| format!("{context}: {error}"))?;
                offset = parse_list(
                    bytes,
                    offset,
                    table,
                    &context,
                    layout.read_mode,
                    &mut tables,
                )?;
            }
            TableKind::Special100 => {
                offset = skip_variable_block(bytes, offset, false)
                    .map_err(|error| format!("{context}: {error}"))?;
                offset = parse_list(
                    bytes,
                    offset,
                    table,
                    &context,
                    layout.read_mode,
                    &mut tables,
                )?;
            }
            TableKind::Fixed => {
                offset = parse_list(
                    bytes,
                    offset,
                    table,
                    &context,
                    layout.read_mode,
                    &mut tables,
                )?;
            }
        }
    }

    if offset != bytes.len() {
        return Err(format!(
            "schema ended at {offset}, file has {} bytes ({} trailing)",
            bytes.len(),
            bytes.len().saturating_sub(offset)
        ));
    }
    Ok(ParsedTables::new(tables))
}

const MAX_TABLE_ROWS: usize = 1_000_000;
const MAX_TABLE_BLOCKS: usize = 10_000;
const MAX_RECORD_SIZE: usize = 16 * 1024 * 1024;

fn parse_list(
    bytes: &[u8],
    offset: usize,
    table: &Table,
    context: &str,
    mode: ReadMode,
    tables: &mut HashMap<String, Vec<Record>>,
) -> Result<usize, String> {
    match mode {
        ReadMode::CountOnly => parse_count_only_table(bytes, offset, table, context, tables),
        ReadMode::SizedLists => parse_sized_table(bytes, offset, table, context, tables),
        ReadMode::MppcLists => parse_mppc_table(bytes, offset, table, context, tables),
    }
}

fn parse_count_only_table(
    bytes: &[u8],
    offset: usize,
    table: &Table,
    context: &str,
    tables: &mut HashMap<String, Vec<Record>>,
) -> Result<usize, String> {
    let count = read_u32(bytes, offset)? as usize;
    if count > MAX_TABLE_ROWS {
        return Err(format!("{context} has unreasonable row count {count}"));
    }
    let start = offset.checked_add(4).ok_or("table offset overflow")?;
    if table.record_size == 0 {
        if count != 0 {
            return Err(format!("{context} has records but no record size"));
        }
        return Ok(start);
    }
    parse_plain_rows(
        bytes,
        start,
        count,
        table.record_size,
        table,
        context,
        tables,
    )
}

fn parse_sized_table(
    bytes: &[u8],
    offset: usize,
    table: &Table,
    context: &str,
    tables: &mut HashMap<String, Vec<Record>>,
) -> Result<usize, String> {
    // This format stores a four-byte list marker, row count, and the actual
    // record stride before each uncompressed row array.
    let count_offset = advance(bytes, offset, 1, 4)?;
    let count = read_u32(bytes, count_offset)? as usize;
    if count > MAX_TABLE_ROWS {
        return Err(format!("{context} has unreasonable row count {count}"));
    }
    let stride_offset = advance(bytes, count_offset, 1, 4)?;
    let stored_stride = read_u32(bytes, stride_offset)? as usize;
    let record_size = if count == 0 && stored_stride == 0 {
        table.record_size
    } else {
        stored_stride
    };
    if record_size == 0 || record_size > MAX_RECORD_SIZE {
        return Err(format!(
            "{context} has invalid stored record size {stored_stride}"
        ));
    }
    let start = advance(bytes, stride_offset, 1, 4)?;
    parse_plain_rows(bytes, start, count, record_size, table, context, tables)
}

fn parse_plain_rows(
    bytes: &[u8],
    start: usize,
    count: usize,
    record_size: usize,
    table: &Table,
    context: &str,
    tables: &mut HashMap<String, Vec<Record>>,
) -> Result<usize, String> {
    if record_size == 0 || record_size > MAX_RECORD_SIZE {
        return Err(format!("{context} has invalid record size {record_size}"));
    }
    validate_field_bounds(table, record_size, context)?;
    let end = advance(bytes, start, count, record_size)
        .map_err(|error| format!("{context} has {count} rows: {error}"))?;
    if !table.fields.is_empty() {
        let mut records = Vec::with_capacity(count);
        for index in 0..count {
            let begin = start + index * record_size;
            records.push(decode_record(&bytes[begin..begin + record_size], table)?);
        }
        tables.insert(table.name.clone(), records);
    }
    Ok(end)
}

fn parse_mppc_table(
    bytes: &[u8],
    offset: usize,
    table: &Table,
    context: &str,
    tables: &mut HashMap<String, Vec<Record>>,
) -> Result<usize, String> {
    let count = read_u32(bytes, offset)? as usize;
    if count > MAX_TABLE_ROWS {
        return Err(format!("{context} has unreasonable MPPC row count {count}"));
    }
    let index_start = offset.checked_add(4).ok_or("MPPC index offset overflow")?;
    if count == 0 {
        // An empty MPPC list consists only of its count. There is no index or
        // payload-length word to consume before the following table.
        return Ok(index_start);
    }

    let index_end = advance(bytes, index_start, count, 6)
        .map_err(|error| format!("{context} MPPC index: {error}"))?;
    let total_bytes = read_u32(bytes, index_end)? as usize;
    let payload_start = advance(bytes, index_end, 1, 4)?;
    let payload_end = advance(bytes, payload_start, total_bytes, 1)
        .map_err(|error| format!("{context} MPPC payload: {error}"))?;

    if !table.fields.is_empty() {
        if table.record_size == 0 || table.record_size > MAX_RECORD_SIZE {
            return Err(format!(
                "{context} has catalogue fields but no verified record size"
            ));
        }
        validate_field_bounds(table, table.record_size, context)?;
    }

    let mut sum = 0usize;
    let mut records = if table.fields.is_empty() {
        None
    } else {
        Some(Vec::with_capacity(count))
    };
    for row in 0..count {
        let entry = index_start + row * 6;
        let id = read_u32(bytes, entry)?;
        let packed_size = u16::from_le_bytes(
            bytes[entry + 4..entry + 6]
                .try_into()
                .map_err(|_| format!("{context} has a truncated MPPC index"))?,
        ) as usize;
        if packed_size == 0 {
            return Err(format!(
                "{context} MPPC row {row} has a zero compressed size"
            ));
        }
        let row_end = sum
            .checked_add(packed_size)
            .ok_or("MPPC row size overflow")?;
        if row_end > total_bytes {
            return Err(format!("{context} MPPC row {row} exceeds its payload"));
        }

        if let Some(decoded_records) = records.as_mut() {
            let packed_start = payload_start + sum;
            let decoded = decode_mppc(
                &bytes[packed_start..packed_start + packed_size],
                table.record_size,
            )
            .map_err(|error| format!("{context} MPPC row {row} (ID {id}): {error}"))?;
            if let Some(id_field) = table.fields.iter().find(|field| field.name == "ID") {
                if id_field.offset == 0 && id_field.size == 4 {
                    let decoded_id = u32::from_le_bytes(decoded[..4].try_into().unwrap());
                    if decoded_id != id {
                        return Err(format!(
                            "{context} MPPC index ID {id} differs from decoded ID {decoded_id} at row {row}"
                        ));
                    }
                }
            }
            decoded_records.push(decode_record(&decoded, table)?);
        }
        sum = row_end;
    }
    if sum != total_bytes {
        return Err(format!(
            "{context} MPPC index totals {sum} bytes, block declares {total_bytes}"
        ));
    }
    if let Some(decoded_records) = records {
        tables.insert(table.name.clone(), decoded_records);
    }
    Ok(payload_end)
}

fn validate_field_bounds(table: &Table, record_size: usize, context: &str) -> Result<(), String> {
    for field in &table.fields {
        let end = field
            .offset
            .checked_add(field.size)
            .ok_or("record field offset overflow")?;
        if end > record_size {
            return Err(format!(
                "{context} field {} ends at {end}, beyond the {record_size}-byte row",
                field.name
            ));
        }
    }
    Ok(())
}

fn skip_header_control(bytes: &[u8], offset: usize, mode: ReadMode) -> Result<usize, String> {
    // The first AUTO section is timestamp + byte length + opaque header data.
    let length = read_u32(
        bytes,
        offset.checked_add(4).ok_or("header control overflow")?,
    )? as usize;
    let mut end = advance(bytes, offset, 1, 8)?;
    end = advance(bytes, end, length, 1)?;
    if mode == ReadMode::MppcLists {
        end = skip_exporter_segments(bytes, end)?;
    }
    Ok(end)
}

fn skip_exporter_segments(bytes: &[u8], mut offset: usize) -> Result<usize, String> {
    // MPPC exports can carry two opaque control segments before table zero.
    // AB7689DD has a trailing timestamp; EE35679F does not.
    for _ in 0..4 {
        let Some(raw_tag) = bytes.get(offset..offset.saturating_add(4)) else {
            break;
        };
        let tag = u32::from_le_bytes(raw_tag.try_into().unwrap());
        if tag != 0xab76_89dd && tag != 0xee35_679f {
            break;
        }
        let length = read_u32(
            bytes,
            offset.checked_add(4).ok_or("exporter segment overflow")?,
        )? as usize;
        let mut end = advance(bytes, offset, 1, 8)?;
        end = advance(bytes, end, length, 1)?;
        if tag == 0xab76_89dd {
            end = advance(bytes, end, 1, 4)?;
        }
        offset = end;
    }
    Ok(offset)
}

fn decode_mppc(packed: &[u8], expected_size: usize) -> Result<Vec<u8>, String> {
    if expected_size == 0 || expected_size > MAX_RECORD_SIZE {
        return Err(format!("invalid MPPC output size {expected_size}"));
    }
    if expected_size <= 8192 {
        return decode_mppc_packet(packed, expected_size);
    }
    match decode_mppc_framed(packed, expected_size) {
        Ok(decoded) => Ok(decoded),
        Err(framed_error) => match decode_mppc_packet(packed, expected_size) {
            Ok(decoded) => Ok(decoded),
            Err(flat_error) => Err(format!(
                "8 KiB segments: {framed_error}; continuous stream: {flat_error}"
            )),
        },
    }
}

fn decode_mppc_framed(packed: &[u8], expected_size: usize) -> Result<Vec<u8>, String> {
    let mut output = Vec::with_capacity(expected_size);
    let mut input = 0usize;
    while output.len() < expected_size {
        if packed.len().saturating_sub(input) < 2 {
            return Err("truncated MPPC segment header".to_string());
        }
        let header = u16::from_le_bytes([packed[input], packed[input + 1]]);
        input += 2;
        let packed_size = (header & 0x7fff) as usize;
        let target_size = (expected_size - output.len()).min(8192);
        if packed_size == 0 || packed_size > packed.len().saturating_sub(input) {
            return Err("invalid MPPC segment size".to_string());
        }
        let segment = &packed[input..input + packed_size];
        input += packed_size;
        if (header & 0x8000) != 0 {
            output.extend_from_slice(&decode_mppc_packet(segment, target_size)?);
        } else {
            if packed_size != target_size {
                return Err("uncompressed MPPC segment has the wrong size".to_string());
            }
            output.extend_from_slice(segment);
        }
    }
    if input != packed.len() {
        return Err("trailing bytes after MPPC segments".to_string());
    }
    Ok(output)
}

fn decode_mppc_packet(packed: &[u8], expected_size: usize) -> Result<Vec<u8>, String> {
    let mut bits = MppcBits::new(packed);
    let mut output = Vec::with_capacity(expected_size);
    let mut history_start = 0usize;
    while output.len() < expected_size {
        if bits.read(1)? == 0 {
            output.push(bits.read(7)? as u8);
            continue;
        }
        if bits.read(1)? == 0 {
            output.push((0x80 | bits.read(7)?) as u8);
            continue;
        }
        let distance: usize = if bits.read(1)? == 0 {
            320 + bits.read(13)? as usize
        } else if bits.read(1)? == 0 {
            64 + bits.read(8)? as usize
        } else {
            bits.read(6)? as usize
        };
        if distance == 0 {
            bits.align()?;
            history_start = output.len();
            continue;
        }
        let mut ones = 0usize;
        while bits.read(1)? != 0 {
            ones += 1;
            if ones > 11 {
                return Err("invalid MPPC match-length prefix".to_string());
            }
        }
        let length = if ones == 0 {
            3
        } else {
            (1usize << (ones + 1)) + bits.read(ones + 1)? as usize
        };
        if distance > 8191
            || distance > output.len().saturating_sub(history_start)
            || length > expected_size.saturating_sub(output.len())
        {
            return Err("MPPC reference escapes the current history or output record".to_string());
        }
        for _ in 0..length {
            let value = output[output.len() - distance];
            output.push(value);
        }
    }

    if bits.remaining() >= 10 && bits.peek(10)? == 0x3c0 {
        bits.read(10)?;
        bits.align()?;
    }
    if bits.remaining() > 31 || !bits.rest_is_zero()? {
        return Err("MPPC stream contains unconsumed non-padding data".to_string());
    }
    Ok(output)
}

struct MppcBits<'a> {
    bytes: &'a [u8],
    bit: usize,
}

impl<'a> MppcBits<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, bit: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_mul(8).saturating_sub(self.bit)
    }

    fn read(&mut self, count: usize) -> Result<u32, String> {
        if count > 24 || count > self.remaining() {
            return Err("truncated MPPC bit stream".to_string());
        }
        let mut value = 0u32;
        for _ in 0..count {
            value = (value << 1) | u32::from((self.bytes[self.bit / 8] >> (7 - self.bit % 8)) & 1);
            self.bit += 1;
        }
        Ok(value)
    }

    fn peek(&mut self, count: usize) -> Result<u32, String> {
        let bit = self.bit;
        let value = self.read(count)?;
        self.bit = bit;
        Ok(value)
    }

    fn align(&mut self) -> Result<(), String> {
        let padding = (8 - self.bit % 8) % 8;
        if padding > self.remaining() || (padding > 0 && self.read(padding)? != 0) {
            return Err("invalid MPPC byte-alignment padding".to_string());
        }
        Ok(())
    }

    fn rest_is_zero(&mut self) -> Result<bool, String> {
        while self.remaining() > 0 {
            if self.read(1)? != 0 {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

fn decode_record(bytes: &[u8], table: &Table) -> Result<Record, String> {
    let mut record = HashMap::with_capacity(table.fields.len());
    for field in &table.fields {
        let end = field
            .offset
            .checked_add(field.size)
            .ok_or("record field overflow")?;
        let raw = bytes.get(field.offset..end).ok_or_else(|| {
            format!(
                "table {} field {} exceeds its record",
                table.name, field.name
            )
        })?;
        let value = match field.kind {
            FieldKind::Int => {
                let value = match raw.len() {
                    2 => i64::from(i16::from_le_bytes(raw.try_into().unwrap())),
                    4 => i64::from(i32::from_le_bytes(raw.try_into().unwrap())),
                    8 => i64::from_le_bytes(raw.try_into().unwrap()),
                    _ => {
                        return Err(format!(
                            "unsupported integer width {} in {}",
                            raw.len(),
                            field.name
                        ))
                    }
                };
                FieldValue::Int(value)
            }
            FieldKind::Float => {
                let value = match raw.len() {
                    4 => f64::from(f32::from_le_bytes(raw.try_into().unwrap())),
                    8 => f64::from_le_bytes(raw.try_into().unwrap()),
                    _ => {
                        return Err(format!(
                            "unsupported float width {} in {}",
                            raw.len(),
                            field.name
                        ))
                    }
                };
                if !value.is_finite() {
                    return Err(format!("non-finite float in {}", field.name));
                }
                FieldValue::Float(value)
            }
            FieldKind::WString => {
                let units: Vec<u16> = raw
                    .chunks_exact(2)
                    .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                    .take_while(|unit| *unit != 0)
                    .collect();
                FieldValue::Text(String::from_utf16_lossy(&units))
            }
            FieldKind::GbkString => {
                let raw = nul_terminated(raw);
                FieldValue::Text(encoding_rs::GBK.decode(raw).0.into_owned())
            }
            FieldKind::Bytes => FieldValue::Bytes(raw.to_vec()),
        };
        record.insert(field.name.clone(), value);
    }
    Ok(record)
}

fn skip_variable_block(bytes: &[u8], offset: usize, has_tail: bool) -> Result<usize, String> {
    let length = read_u32(
        bytes,
        offset.checked_add(4).ok_or("variable block overflow")?,
    )? as usize;
    let mut end = advance(bytes, offset, 1, 8)?;
    end = advance(bytes, end, length, 1)?;
    if has_tail {
        end = advance(bytes, end, 1, 4)?;
    }
    Ok(end)
}

fn nul_terminated(bytes: &[u8]) -> &[u8] {
    &bytes[..bytes
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(bytes.len())]
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let end = offset
        .checked_add(4)
        .ok_or("elements.data offset overflow")?;
    let raw = bytes
        .get(offset..end)
        .ok_or_else(|| format!("truncated elements.data at offset {offset}"))?;
    Ok(u32::from_le_bytes(raw.try_into().unwrap()))
}

fn advance(bytes: &[u8], offset: usize, count: usize, size: usize) -> Result<usize, String> {
    let end = count
        .checked_mul(size)
        .and_then(|length| offset.checked_add(length))
        .ok_or("elements.data size overflow")?;
    if end > bytes.len() {
        return Err(format!(
            "elements.data extends to {end}, beyond {} bytes",
            bytes.len()
        ));
    }
    Ok(end)
}

#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) enum TestValue<'a> {
    Int(i64),
    Float(f64),
    Text(&'a str),
    Bytes(&'a [u8]),
}

#[cfg(test)]
pub(crate) fn synthetic_record(
    version: u32,
    variant: &str,
    table_name: &str,
    values: &[(&str, TestValue<'_>)],
) -> Result<Vec<u8>, String> {
    let layout = layouts_for(version)?
        .into_iter()
        .find(|layout| layout.variant == variant)
        .ok_or_else(|| format!("missing synthetic layout {variant}"))?;
    let table = layout
        .tables
        .iter()
        .find(|table| table.name == table_name)
        .ok_or_else(|| format!("missing synthetic table {table_name}"))?;
    let mut record = vec![0; table.record_size];
    for (name, value) in values {
        let field = table
            .fields
            .iter()
            .find(|field| field.name == *name)
            .ok_or_else(|| format!("missing synthetic field {table_name}.{name}"))?;
        let end = field.offset + field.size;
        let target = record
            .get_mut(field.offset..end)
            .ok_or_else(|| format!("synthetic field {table_name}.{name} exceeds record"))?;
        match (field.kind, value) {
            (FieldKind::Int, TestValue::Int(value)) => match target.len() {
                2 => target.copy_from_slice(
                    &i16::try_from(*value)
                        .map_err(|_| "int16 test value overflow")?
                        .to_le_bytes(),
                ),
                4 => target.copy_from_slice(
                    &i32::try_from(*value)
                        .map_err(|_| "int32 test value overflow")?
                        .to_le_bytes(),
                ),
                8 => target.copy_from_slice(&value.to_le_bytes()),
                _ => return Err(format!("unsupported integer test width {}", target.len())),
            },
            (FieldKind::Float, TestValue::Float(value)) => match target.len() {
                4 => target.copy_from_slice(&(*value as f32).to_le_bytes()),
                8 => target.copy_from_slice(&value.to_le_bytes()),
                _ => return Err(format!("unsupported float test width {}", target.len())),
            },
            (FieldKind::WString, TestValue::Text(value)) => {
                for (index, unit) in value.encode_utf16().enumerate() {
                    let start = index * 2;
                    if start + 2 > target.len() {
                        break;
                    }
                    target[start..start + 2].copy_from_slice(&unit.to_le_bytes());
                }
            }
            (FieldKind::GbkString, TestValue::Text(value)) => {
                let (encoded, _, _) = encoding_rs::GBK.encode(value);
                let count = encoded.len().min(target.len());
                target[..count].copy_from_slice(&encoded[..count]);
            }
            (FieldKind::Bytes, TestValue::Bytes(value)) => {
                let count = value.len().min(target.len());
                target[..count].copy_from_slice(&value[..count]);
            }
            _ => {
                return Err(format!(
                    "test value type does not match {table_name}.{name}"
                ))
            }
        }
    }
    Ok(record)
}

#[cfg(test)]
pub(crate) fn synthetic_file(
    version: u32,
    variant: &str,
    records: &[(&str, Vec<Vec<u8>>)],
) -> Result<Vec<u8>, String> {
    let layout = layouts_for(version)?
        .into_iter()
        .find(|layout| layout.variant == variant)
        .ok_or_else(|| format!("missing synthetic layout {variant}"))?;
    synthetic_file_for_layout(&layout, records)
}

#[cfg(test)]
fn synthetic_file_for_layout(
    layout: &Layout,
    records: &[(&str, Vec<Vec<u8>>)],
) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(0x3000_0000u32 | layout.version).to_le_bytes());

    for table in &layout.tables {
        bytes.resize(bytes.len() + table.skip_bytes, 0);
        match table.kind {
            TableKind::HeaderControl => {
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
                if layout.read_mode == ReadMode::MppcLists {
                    append_synthetic_exporter_segments(&mut bytes);
                }
                append_synthetic_list(&mut bytes, table, records, layout.read_mode)?;
            }
            TableKind::Conversation => bytes.extend_from_slice(&0u32.to_le_bytes()),
            TableKind::Special20 => {
                bytes.extend_from_slice(&0xab76_89ddu32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
                append_synthetic_list(&mut bytes, table, records, layout.read_mode)?;
            }
            TableKind::Special100 => {
                bytes.extend_from_slice(&0xee35_679fu32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
                append_synthetic_list(&mut bytes, table, records, layout.read_mode)?;
            }
            TableKind::Fixed => {
                append_synthetic_list(&mut bytes, table, records, layout.read_mode)?
            }
        }
    }
    Ok(bytes)
}

#[cfg(test)]
fn append_synthetic_exporter_segments(bytes: &mut Vec<u8>) {
    bytes.extend_from_slice(&0xab76_89ddu32.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&0xee35_679fu32.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
}

#[cfg(test)]
fn append_synthetic_list(
    bytes: &mut Vec<u8>,
    table: &Table,
    records: &[(&str, Vec<Vec<u8>>)],
    mode: ReadMode,
) -> Result<(), String> {
    let rows = records
        .iter()
        .find(|(name, _)| *name == table.name)
        .map(|(_, rows)| rows.as_slice())
        .unwrap_or(&[]);
    match mode {
        ReadMode::CountOnly => {
            bytes.extend_from_slice(&(rows.len() as u32).to_le_bytes());
            for record in rows {
                if record.len() != table.record_size {
                    return Err(format!("wrong synthetic record size for {}", table.name));
                }
                bytes.extend_from_slice(record);
            }
        }
        ReadMode::SizedLists => {
            // Sized-list exporters carry a table marker before count/stride.
            // Use the schema's sequential table index in synthetic fixtures so
            // the self-describing framing probe can exercise unique IDs.
            bytes.extend_from_slice(&((table.index + 1) as u32).to_le_bytes());
            bytes.extend_from_slice(&(rows.len() as u32).to_le_bytes());
            let size = if rows.is_empty() {
                0
            } else {
                table.record_size
            };
            bytes.extend_from_slice(&(size as u32).to_le_bytes());
            for record in rows {
                if record.len() != table.record_size {
                    return Err(format!("wrong synthetic record size for {}", table.name));
                }
                bytes.extend_from_slice(record);
            }
        }
        ReadMode::MppcLists => {
            bytes.extend_from_slice(&(rows.len() as u32).to_le_bytes());
            if !rows.is_empty() {
                let mut packed_rows = Vec::with_capacity(rows.len());
                let mut total = 0usize;
                for record in rows {
                    let packed = encode_mppc_literals(record);
                    total = total
                        .checked_add(packed.len())
                        .ok_or("synthetic MPPC size overflow")?;
                    if packed.len() > u16::MAX as usize {
                        return Err("synthetic MPPC row exceeds index size".into());
                    }
                    packed_rows.push(packed);
                }
                for (row, packed) in rows.iter().zip(&packed_rows) {
                    let id = row
                        .get(..4)
                        .map(|value| u32::from_le_bytes(value.try_into().unwrap()))
                        .unwrap_or(0);
                    bytes.extend_from_slice(&id.to_le_bytes());
                    bytes.extend_from_slice(&(packed.len() as u16).to_le_bytes());
                }
                bytes.extend_from_slice(&(total as u32).to_le_bytes());
                for packed in packed_rows {
                    bytes.extend_from_slice(&packed);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
fn encode_mppc_literals(source: &[u8]) -> Vec<u8> {
    let mut bits = Vec::<bool>::new();
    for byte in source {
        if byte & 0x80 == 0 {
            bits.push(false);
            for shift in (0..7).rev() {
                bits.push((byte >> shift) & 1 != 0);
            }
        } else {
            bits.push(true);
            bits.push(false);
            for shift in (0..7).rev() {
                bits.push((byte >> shift) & 1 != 0);
            }
        }
    }
    pack_test_bits(&bits)
}

#[cfg(test)]
fn pack_test_bits(bits: &[bool]) -> Vec<u8> {
    let mut packed = vec![0u8; (bits.len() + 7) / 8];
    for (index, bit) in bits.iter().enumerate() {
        if *bit {
            packed[index / 8] |= 1 << (7 - index % 8);
        }
    }
    packed
}

#[cfg(test)]
fn synthetic_file_with_conversation(layout: &Layout) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(0x3000_0000u32 | layout.version).to_le_bytes());

    for table in &layout.tables {
        bytes.resize(bytes.len() + table.skip_bytes, 0);
        match table.kind {
            TableKind::HeaderControl => {
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
                if layout.read_mode == ReadMode::MppcLists {
                    append_synthetic_exporter_segments(&mut bytes);
                }
                append_synthetic_list(&mut bytes, table, &[], layout.read_mode).unwrap();
            }
            TableKind::Conversation => {
                // A path-looking byte sequence inside an opaque conversation
                // option must not be mistaken for the next table's boundary.
                bytes.extend_from_slice(&1u32.to_le_bytes());
                let mut conversation = vec![0u8; 132];
                for (index, unit) in "Example dialogue".encode_utf16().enumerate() {
                    let start = 4 + index * 2;
                    conversation[start..start + 2].copy_from_slice(&unit.to_le_bytes());
                }
                bytes.extend_from_slice(&conversation);
                bytes.extend_from_slice(&1u32.to_le_bytes());
                bytes.extend_from_slice(&[0u8; 8]);
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.extend_from_slice(&1u32.to_le_bytes());
                let mut option = vec![0u8; 136];
                option[32..41].copy_from_slice(b"facedata\\");
                bytes.extend_from_slice(&option);
            }
            TableKind::Special20 => {
                bytes.extend_from_slice(&0xab76_89ddu32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
                append_synthetic_list(&mut bytes, table, &[], layout.read_mode).unwrap();
            }
            TableKind::Special100 => {
                bytes.extend_from_slice(&0xee35_679fu32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
                append_synthetic_list(&mut bytes, table, &[], layout.read_mode).unwrap();
            }
            TableKind::Fixed => {
                append_synthetic_list(&mut bytes, table, &[], layout.read_mode).unwrap()
            }
        }
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structure_only_probe_uses_native_sized_and_mppc_framing_without_fields() {
        let v340 = layouts_for(268).unwrap().remove(0);
        let mut v340_bytes = synthetic_file_with_conversation(&v340);
        v340_bytes[..4].copy_from_slice(&(0x3000_0000u32 | 340).to_le_bytes());
        let v340_result = structural_probe(&v340_bytes, 340);
        assert!(v340_result.contains("PASSED"), "{v340_result}");

        let v531 = layouts_for(585).unwrap().remove(0);
        let mut v531_bytes = synthetic_file_with_conversation(&v531);
        v531_bytes[..4].copy_from_slice(&(0x3000_0000u32 | 531).to_le_bytes());
        let v531_result = structural_probe(&v531_bytes, 531);
        assert!(v531_result.contains("PASSED"), "{v531_result}");
    }

    #[test]
    fn self_describing_probes_reach_talk_proc_for_sized_and_mppc_fixtures() {
        let sized = layouts_for(268).unwrap().remove(0);
        let mut sized_bytes = synthetic_file_with_conversation(&sized);
        sized_bytes[..4].copy_from_slice(&(0x3000_0000u32 | 340).to_le_bytes());
        let sized_report = structural_probe(&sized_bytes, 340);
        assert!(
            sized_report.contains("self-describing SizedLists framing PASSED"),
            "{sized_report}"
        );

        let mppc = layouts_for(585).unwrap().remove(0);
        let mut mppc_bytes = synthetic_file_with_conversation(&mppc);
        mppc_bytes[..4].copy_from_slice(&(0x3000_0000u32 | 531).to_le_bytes());
        let mppc_report = structural_probe(&mppc_bytes, 531);
        assert!(
            mppc_report.contains("self-describing MPPC framing PASSED"),
            "{mppc_report}"
        );
    }

    #[test]
    fn self_describing_probes_reject_trailing_bytes() {
        let sized = layouts_for(268).unwrap().remove(0);
        let mut sized_bytes = synthetic_file_with_conversation(&sized);
        sized_bytes[..4].copy_from_slice(&(0x3000_0000u32 | 340).to_le_bytes());
        sized_bytes.push(0);
        assert!(probe_self_describing_sized_lists(&sized_bytes, 340).is_err());

        let mppc = layouts_for(585).unwrap().remove(0);
        let mut mppc_bytes = synthetic_file_with_conversation(&mppc);
        mppc_bytes[..4].copy_from_slice(&(0x3000_0000u32 | 531).to_le_bytes());
        mppc_bytes.push(0);
        assert!(probe_self_describing_mppc_lists(&mppc_bytes, 531).is_err());
    }

    #[test]
    fn self_describing_probes_validate_nonempty_list_lengths_and_mppc_indexes() {
        fn put_u32(bytes: &mut Vec<u8>, value: u32) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        fn put_ab_control(bytes: &mut Vec<u8>) {
            put_u32(bytes, 0xab76_89dd);
            put_u32(bytes, 0);
            put_u32(bytes, 0);
        }
        fn put_ee_control(bytes: &mut Vec<u8>) {
            put_u32(bytes, 0xee35_679f);
            put_u32(bytes, 0);
        }

        let mut sized = Vec::new();
        put_u32(&mut sized, 0x3000_0000 | 340);
        put_u32(&mut sized, 0);
        put_u32(&mut sized, 0);
        put_u32(&mut sized, 1);
        put_u32(&mut sized, 1);
        put_u32(&mut sized, 2);
        sized.extend_from_slice(&[0xaa, 0xbb]);
        put_ab_control(&mut sized);
        put_ee_control(&mut sized);
        put_u32(&mut sized, 2);
        put_u32(&mut sized, 0);
        put_u32(&mut sized, 0);
        put_u32(&mut sized, 0);
        let sized_report = probe_self_describing_sized_lists(&sized, 340).unwrap();
        assert!(sized_report.contains("2 unique list blocks, 1 rows, 1 empty lists"));
        assert!(sized_report.contains("2 interleaved exporter control blocks"));

        let mut mppc = Vec::new();
        put_u32(&mut mppc, 0x3000_0000 | 531);
        put_u32(&mut mppc, 0);
        put_u32(&mut mppc, 0);
        put_ab_control(&mut mppc);
        put_ee_control(&mut mppc);
        put_u32(&mut mppc, 2);
        put_u32(&mut mppc, 101);
        mppc.extend_from_slice(&2u16.to_le_bytes());
        put_u32(&mut mppc, 102);
        mppc.extend_from_slice(&3u16.to_le_bytes());
        put_u32(&mut mppc, 5);
        mppc.extend_from_slice(&[1, 2, 3, 4, 5]);
        put_u32(&mut mppc, 0);
        put_u32(&mut mppc, 0);
        let mppc_report = probe_self_describing_mppc_lists(&mppc, 531).unwrap();
        assert!(mppc_report.contains("2 list blocks, 2 indexed rows, 1 empty lists"));
        assert!(mppc_report.contains("5 packed payload bytes"));
        assert!(mppc_report.contains("2 header exporter controls"));

        // The index claims five bytes but the list declares only four.
        // This must fail before the bytes can be mistaken for TALK_PROC.
        let mut invalid_mppc = mppc;
        invalid_mppc[48..52].copy_from_slice(&4u32.to_le_bytes());
        assert!(probe_self_describing_mppc_lists(&invalid_mppc, 531).is_err());
    }

    #[test]
    fn every_bundled_layout_consumes_special_subtype_rows_and_reaches_eof() {
        let versions: std::collections::BTreeSet<u32> = DATASETS
            .iter()
            .flat_map(|dataset| dataset.lines())
            .filter_map(|line| line.strip_prefix("V|"))
            .filter_map(|rest| rest.split('|').next())
            .filter_map(|version| version.parse().ok())
            .collect();
        assert!(!versions.is_empty());

        for version in versions {
            for layout in layouts_for(version).expect("bundled layout") {
                let special_rows: Vec<(&str, Vec<Vec<u8>>)> = layout
                    .tables
                    .iter()
                    .filter(|table| {
                        matches!(table.kind, TableKind::Special20 | TableKind::Special100)
                    })
                    .map(|table| {
                        let expected_size = match table.kind {
                            TableKind::Special20 => 68,
                            TableKind::Special100 => 148,
                            _ => unreachable!(),
                        };
                        assert_eq!(
                            table.record_size, expected_size,
                            "{} special table {} has an unexpected record size",
                            layout.variant, table.name
                        );
                        (table.name.as_str(), vec![vec![0x5a; table.record_size]; 2])
                    })
                    .collect();
                let bytes = synthetic_file_for_layout(&layout, &special_rows)
                    .unwrap_or_else(|error| panic!("{}: {error}", layout.variant));
                assert!(
                    parse_with_layout(&bytes, &layout).is_ok(),
                    "{}",
                    layout.variant
                );
            }
        }
    }

    #[test]
    fn conversation_payload_cannot_shift_the_face_texture_table() {
        for version in [10, 12, 13, 70, 85, 127] {
            let layouts = layouts_for(version).unwrap();
            assert!(!layouts.is_empty(), "missing v{version} layout");
            for layout in layouts {
                assert!(
                    layout
                        .tables
                        .iter()
                        .any(|table| matches!(table.kind, TableKind::Conversation)),
                    "{} has no TALK_PROC table to exercise",
                    layout.variant
                );
                let bytes = synthetic_file_with_conversation(&layout);
                assert!(
                    parse_with_layout(&bytes, &layout).is_ok(),
                    "{}",
                    layout.variant
                );
            }
        }
    }

    #[test]
    fn prefers_the_field_rich_v70_layout_when_both_variants_match() {
        let layout = layouts_for(70)
            .unwrap()
            .into_iter()
            .max_by_key(|layout| {
                layout
                    .tables
                    .iter()
                    .map(|table| table.fields.len())
                    .sum::<usize>()
            })
            .expect("v70 layout");
        let skill_tome = synthetic_record(70, &layout.variant, "FLYSWORD_ESSENCE", &[])
            .expect("v70 flight record");
        let bytes = synthetic_file_for_layout(&layout, &[("FLYSWORD_ESSENCE", vec![skill_tome])])
            .expect("v70 fixture");
        let parsed = parse_tables(&bytes, 70).expect("choose a usable v70 layout");
        assert_eq!(parsed.get("FLYSWORD_ESSENCE").len(), 1);
    }

    #[test]
    fn reports_the_real_bundled_schema_coverage() {
        for version in [
            7, 10, 12, 13, 27, 70, 85, 127, 156, 159, 268, 340, 402, 531, 585,
        ] {
            assert!(
                has_bundled_layout(version),
                "expected bundled schema for v{version}"
            );
        }
        for version in [999] {
            assert!(
                !has_bundled_layout(version),
                "unexpected bundled schema for v{version}"
            );
        }
    }

    #[test]
    fn rejects_unknown_config_version() {
        assert!(layouts_for(999).unwrap().is_empty());
    }

    #[test]
    fn mppc_decoder_handles_literal_runs_and_backreferences() {
        let mut bits = Vec::new();
        for byte in b"ABC" {
            bits.push(false);
            for shift in (0..7).rev() {
                bits.push((byte >> shift) & 1 != 0);
            }
        }
        // Match token: copy three bytes from distance three.
        bits.extend([true, true, true, true]);
        for shift in (0..6).rev() {
            bits.push((3u8 >> shift) & 1 != 0);
        }
        bits.push(false);
        let packed = pack_test_bits(&bits);
        assert_eq!(decode_mppc_packet(&packed, 6).unwrap(), b"ABCABC");
    }

    #[test]
    fn mppc_table_uses_its_index_and_verifies_the_decoded_id() {
        let record = 42u32.to_le_bytes();
        let packed = encode_mppc_literals(&record);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&42u32.to_le_bytes());
        bytes.extend_from_slice(&(packed.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&(packed.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&packed);

        let table = Table {
            index: 0,
            name: "TEST".into(),
            skip_bytes: 0,
            record_size: 4,
            kind: TableKind::Fixed,
            fields: vec![Field {
                name: "ID".into(),
                offset: 0,
                size: 4,
                kind: FieldKind::Int,
            }],
        };
        let mut parsed = HashMap::new();
        let end = parse_mppc_table(&bytes, 0, &table, "TEST", &mut parsed).unwrap();
        assert_eq!(end, bytes.len());
        assert!(matches!(
            parsed.get("TEST").unwrap()[0].get("ID"),
            Some(FieldValue::Int(42))
        ));
    }

    #[test]
    fn sized_lists_use_the_serialized_record_stride() {
        let layout = layouts_for(268).unwrap().remove(0);
        let table = layout
            .tables
            .iter()
            .find(|table| table.name == "WEAPON_ESSENCE")
            .unwrap();
        let record = vec![0x5a; table.record_size];
        let bytes =
            synthetic_file_for_layout(&layout, &[("WEAPON_ESSENCE", vec![record.clone(), record])])
                .unwrap();
        let parsed = parse_tables(&bytes, 268).unwrap();
        assert_eq!(parsed.get("WEAPON_ESSENCE").len(), 2);
    }
}
