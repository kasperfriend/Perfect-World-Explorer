//! Config-driven elements.data reader for revisions with a DataTranslator schema.
//!
//! The compact schema data in elements_layouts.tsv is derived from the
//! Apache-2.0 DataTranslator configuration files. The reader is independently
//! implemented for the fields Walker consumes.

use std::collections::HashMap;

use super::elements_layout::{FieldValue, ParsedTables, Record};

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

pub(crate) fn parse_tables(bytes: &[u8], version: u32) -> Result<ParsedTables, String> {
    let layouts = layouts_for(version)?;
    if layouts.is_empty() {
        return Err(format!("no bundled elements.data schema for v{version}"));
    }

    let mut successes: Vec<(String, ParsedTables)> = Vec::new();
    let mut failures = Vec::new();
    for layout in &layouts {
        match parse_with_layout(bytes, layout) {
            Ok(parsed) => successes.push((layout.variant.clone(), parsed)),
            Err(error) => failures.push(format!("{}: {error}", layout.variant)),
        }
    }

    match successes.len() {
        0 => Err(format!(
            "no configured layout matched elements.data v{version}: {}",
            failures.into_iter().take(3).collect::<Vec<_>>().join("; ")
        )),
        1 => Ok(successes.remove(0).1),
        _ => {
            let first = &successes[0].1;
            if successes.iter().skip(1).all(|(_, parsed)| parsed == first) {
                Ok(successes.remove(0).1)
            } else {
                Err(format!(
                    "ambiguous configured layouts for elements.data v{version}: {}",
                    successes
                        .iter()
                        .map(|(variant, _)| variant.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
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
        offset = advance(bytes, offset, 1, table.skip_bytes)?;
        match table.kind {
            TableKind::Conversation => offset = skip_conversation(bytes, offset)?,
            TableKind::Special20 => offset = skip_variable_block(bytes, offset, true)?,
            TableKind::Special100 => offset = skip_variable_block(bytes, offset, false)?,
            TableKind::Fixed => {
                let count = read_u32(bytes, offset)? as usize;
                let start = offset.checked_add(4).ok_or("table offset overflow")?;
                if table.record_size == 0 {
                    if count != 0 {
                        return Err(format!(
                            "table {} has records but a zero record size",
                            table.index
                        ));
                    }
                    offset = start;
                    continue;
                }
                let end = advance(bytes, start, count, table.record_size)?;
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
                offset = end;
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

fn skip_conversation(bytes: &[u8], offset: usize) -> Result<usize, String> {
    let haystack = bytes
        .get(offset..)
        .ok_or("conversation offset exceeds file")?;
    let patterns: [&[u8]; 2] = [b"facedata\\", b"facedata/"];
    let marker = patterns
        .iter()
        .filter_map(|pattern| {
            haystack
                .windows(pattern.len())
                .position(|window| window.eq_ignore_ascii_case(pattern))
                .map(|position| offset + position)
        })
        .min()
        .ok_or_else(|| "conversation terminator path facedata\\ was not found".to_string())?;
    let end = marker
        .checked_sub(72)
        .ok_or("conversation marker is before its next-table header")?;
    if end < offset {
        return Err("conversation marker is too close to the table start".to_string());
    }
    Ok(end)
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
    let mut conversation_pending = false;

    for table in &layout.tables {
        bytes.resize(bytes.len() + table.skip_bytes, 0);
        match table.kind {
            TableKind::Conversation => conversation_pending = true,
            TableKind::Special20 => {
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
            }
            TableKind::Special100 => {
                bytes.extend_from_slice(&0u32.to_le_bytes());
                bytes.extend_from_slice(&0u32.to_le_bytes());
            }
            TableKind::Fixed => {
                let supplied = records
                    .iter()
                    .find(|(name, _)| *name == table.name)
                    .map(|(_, rows)| rows.as_slice())
                    .unwrap_or(&[]);
                let generated_marker;
                let rows = if conversation_pending && supplied.is_empty() {
                    if table.skip_bytes != 0 || table.record_size < 77 {
                        return Err(
                            "synthetic conversation fixture has an unexpected face-table layout"
                                .to_string(),
                        );
                    }
                    let mut marker = vec![0; table.record_size];
                    marker[68..77].copy_from_slice(b"facedata\\");
                    generated_marker = vec![marker];
                    generated_marker.as_slice()
                } else {
                    supplied
                };
                if conversation_pending {
                    if table.skip_bytes != 0
                        || rows
                            .first()
                            .and_then(|record| record.get(68..77))
                            .map_or(true, |bytes| !bytes.eq_ignore_ascii_case(b"facedata\\"))
                    {
                        return Err(
                            "synthetic face record lacks the conversation face-path marker"
                                .to_string(),
                        );
                    }
                    conversation_pending = false;
                }
                bytes.extend_from_slice(&(rows.len() as u32).to_le_bytes());
                for record in rows {
                    if record.len() != table.record_size {
                        return Err(format!("wrong synthetic record size for {}", table.name));
                    }
                    bytes.extend_from_slice(record);
                }
            }
        }
    }
    if conversation_pending {
        return Err("conversation table had no following face texture table".to_string());
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_bundled_layout_skips_variable_sections_and_reaches_eof() {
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
                let bytes = synthetic_file_for_layout(&layout, &[])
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
    fn rejects_unknown_config_version() {
        assert!(layouts_for(999).unwrap().is_empty());
    }
}
