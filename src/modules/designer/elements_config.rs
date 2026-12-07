//! Config-driven elements.data reader for revisions with a DataTranslator schema.
//!
//! The compact schema data in elements_layouts.tsv is derived from the
//! Apache-2.0 DataTranslator configuration files. The reader is independently
//! implemented for the fields Walker consumes.

use std::collections::HashMap;

use super::elements_layout::{skip_talk_proc, FieldValue, ParsedTables, Record};

#[derive(Clone, Copy)]
enum TableKind {
    Fixed,
    Special20,
    Special100,
    Conversation,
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
    tables: Vec<Table>,
}

pub(crate) fn has_bundled_layout(version: u32) -> bool {
    layouts_for(version)
        .map(|layouts| !layouts.is_empty())
        .unwrap_or(false)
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
                let field_coverage = layout
                    .tables
                    .iter()
                    .map(|table| table.fields.len())
                    .sum();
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
                        best
                            .iter()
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
                    if parts.len() != 5 {
                        return Err(format!(
                            "bad layout header at schema line {}",
                            line_number + 1
                        ));
                    }
                    if parse_number::<u32>(parts[1], line_number)? != version {
                        continue;
                    }
                    current = Some(Layout {
                        version,
                        variant: parts[2].to_string(),
                        conversation_index: parse_number(parts[3], line_number)?,
                        table_count: parse_number(parts[4], line_number)?,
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
        match table.kind {
            TableKind::Conversation => {
                offset =
                    skip_talk_proc(bytes, offset).map_err(|error| format!("{context}: {error}"))?;
            }
            TableKind::Special20 => {
                // Skill-tome subtype data has a variable block followed by
                // the ordinary counted array of fixed-size subtype records.
                offset = skip_variable_block(bytes, offset, true)
                    .map_err(|error| format!("{context}: {error}"))?;
                offset = parse_fixed_table(bytes, offset, table, &context, &mut tables)?;
            }
            TableKind::Special100 => {
                // The Windows MD5/control payload precedes the normal
                // NPC_WAR_TOWERBUILD_SERVICE array in elements.data.
                offset = skip_variable_block(bytes, offset, false)
                    .map_err(|error| format!("{context}: {error}"))?;
                offset = parse_fixed_table(bytes, offset, table, &context, &mut tables)?;
            }
            TableKind::Fixed => {
                offset = parse_fixed_table(bytes, offset, table, &context, &mut tables)?;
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

fn parse_fixed_table(
    bytes: &[u8],
    offset: usize,
    table: &Table,
    context: &str,
    tables: &mut HashMap<String, Vec<Record>>,
) -> Result<usize, String> {
    let count = read_u32(bytes, offset)
        .map_err(|error| format!("{context} count: {error}"))? as usize;
    let start = offset.checked_add(4).ok_or("table offset overflow")?;
    if table.record_size == 0 {
        if count != 0 {
            return Err(format!("{context} has records but a zero record size"));
        }
        return Ok(start);
    }

    let end = advance(bytes, start, count, table.record_size).map_err(|error| {
        format!("{context} has {count} records at offset {offset}: {error}")
    })?;
    if !table.fields.is_empty() {
        let mut records = Vec::with_capacity(count);
        for index in 0..count {
            let begin = start + index * table.record_size;
            records.push(decode_record(
                &bytes[begin..begin + table.record_size],
                table,
            )?);
        }
        tables.insert(table.name.clone(), records);
    }
    Ok(end)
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
            TableKind::Conversation => bytes.extend_from_slice(&0u32.to_le_bytes()),
            TableKind::Special20 => {
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
                append_synthetic_fixed_rows(&mut bytes, table, records)?;
            }
            TableKind::Special100 => {
                bytes.extend_from_slice(&0xee35_679fu32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
                append_synthetic_fixed_rows(&mut bytes, table, records)?;
            }
            TableKind::Fixed => append_synthetic_fixed_rows(&mut bytes, table, records)?,
        }
    }
    Ok(bytes)
}

#[cfg(test)]
fn append_synthetic_fixed_rows(
    bytes: &mut Vec<u8>,
    table: &Table,
    records: &[(&str, Vec<Vec<u8>>)],
) -> Result<(), String> {
    let rows = records
        .iter()
        .find(|(name, _)| *name == table.name)
        .map(|(_, rows)| rows.as_slice())
        .unwrap_or(&[]);
    bytes.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    for record in rows {
        if record.len() != table.record_size {
            return Err(format!("wrong synthetic record size for {}", table.name));
        }
        bytes.extend_from_slice(record);
    }
    Ok(())
}

#[cfg(test)]
fn synthetic_file_with_conversation(layout: &Layout) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(0x3000_0000u32 | layout.version).to_le_bytes());

    for table in &layout.tables {
        bytes.resize(bytes.len() + table.skip_bytes, 0);
        match table.kind {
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
                bytes.extend_from_slice(&1u32.to_le_bytes()); // one window
                bytes.extend_from_slice(&[0u8; 8]); // window ID and parent ID
                bytes.extend_from_slice(&0u32.to_le_bytes()); // empty window text
                bytes.extend_from_slice(&1u32.to_le_bytes()); // one option
                let mut option = vec![0u8; 136];
                option[32..41].copy_from_slice(b"facedata\\");
                bytes.extend_from_slice(&option);
            }
            TableKind::Special20 => {
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
            }
            TableKind::Special100 => {
                bytes.extend_from_slice(&0xee35_679fu32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
            }
            TableKind::Fixed => bytes.extend_from_slice(&0u32.to_le_bytes()),
        }
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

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
                layout.tables.iter().map(|table| table.fields.len()).sum::<usize>()
            })
            .expect("v70 layout");
        let skill_tome = synthetic_record(70, &layout.variant, "FLYSWORD_ESSENCE", &[])
            .expect("v70 flight record");
        let bytes = synthetic_file_for_layout(
            &layout,
            &[("FLYSWORD_ESSENCE", vec![skill_tome])],
        )
        .expect("v70 fixture");
        let parsed = parse_tables(&bytes, 70).expect("choose a usable v70 layout");
        assert_eq!(parsed.get("FLYSWORD_ESSENCE").len(), 1);
    }

    #[test]
    fn reports_the_real_bundled_schema_coverage() {
        for version in [10, 12, 13, 70, 85, 127, 159] {
            assert!(
                has_bundled_layout(version),
                "expected bundled schema for v{version}"
            );
        }
        for version in [268, 340, 402, 531, 585, 999] {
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
}
