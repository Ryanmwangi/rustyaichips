//! A small, purpose-built parser for `rustc --emit=mir`'s text output.
//!
//! This is **not** a general MIR parser. It looks for exactly three kinds
//! of line, which is all [`crate::infer_parameter_permissions`] needs:
//!
//! 1. The target function's signature line: `fn <name>(_1: T1, _2: T2, ...) -> Tout {`
//! 2. `debug <source_name> => _<id>;` lines, mapping a parameter's
//!    source-level name to its MIR local id.
//! 3. `drop(_<id>)` occurrences anywhere in the function body.
//!
//! `rustc` itself prints, verbatim, at the top of this output: *"This
//! output format is intended for human consumers only and is subject to
//! change without notice."* That warning is the honest scope of this
//! module: it is a small, isolated place that knows how to read today's
//! format. If a future `rustc` changes it, this is the one file that
//! needs updating — nothing in [`crate::ParameterPermission`] or anything
//! downstream of it would need to change, since they only ever see the
//! parsed result, never the text.

use std::collections::HashMap;

/// One parameter as read directly out of the function's MIR signature
/// line, before permissions are decided.
#[derive(Debug, Clone, PartialEq)]
pub struct RawParameter {
    /// The MIR local id, e.g. `1` for `_1`.
    pub local: u32,
    /// The parameter's type as rustc printed it, e.g. `"Tensor"` or
    /// `"&Tensor"`.
    pub ty: String,
}

impl RawParameter {
    /// Whether this parameter's real, compiler-checked type is a
    /// reference (`&...`) rather than an owned value. This is the one
    /// fact this whole crate exists to extract.
    pub fn is_reference(&self) -> bool {
        self.ty.trim_start().starts_with('&')
    }
}

/// Everything this parser could determine about one function from a
/// `rustc --emit=mir` text dump.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParsedFunction {
    /// Parameters in declaration order (MIR local `_1`, `_2`, ... - `_0`
    /// is always the return slot and is never included here).
    pub parameters: Vec<RawParameter>,
    /// MIR local id -> source-level name, from `debug ... => _N;` lines.
    pub debug_names: HashMap<u32, String>,
    /// Every local id that appears as the target of a `drop(_N)`
    /// statement anywhere in the function body - i.e. a value the
    /// compiler determined still needed disposing of at some point,
    /// meaning this local's scope really did own it up to that point.
    pub dropped_locals: std::collections::HashSet<u32>,
}

/// Find `fn <name>(...)`  `{ ... }` in `mir_text` (matching braces to find
/// the end, so functions after this one in the same file don't get
/// swept in) and parse it. Returns `None` if the function isn't found.
pub fn parse_function(mir_text: &str, function_name: &str) -> Option<ParsedFunction> {
    let needle = format!("fn {function_name}(");
    let start = mir_text.find(&needle)?;
    let after_name = &mir_text[start + needle.len()..];

    // Parse the parameter list: text up to the matching ')', tracking
    // bracket depth so a type like `Vec<(u32, u32)>` doesn't confuse the
    // parameter-list boundary.
    let (param_list, rest) = split_at_matching_paren(after_name)?;
    let parameters = parse_parameter_list(param_list);

    // Isolate the function body: from the first '{' after the signature,
    // to its matching '}', by brace depth.
    let body_start = rest.find('{')?;
    let body = &rest[body_start..];
    let body = take_matching_braces(body)?;

    let debug_names = parse_debug_names(body);
    let dropped_locals = parse_dropped_locals(body);

    Some(ParsedFunction {
        parameters,
        debug_names,
        dropped_locals,
    })
}

/// Given text starting right after an opening `(`, return `(inside,
/// after)` where `inside` is everything up to (not including) the
/// matching `)`, and `after` is everything following that `)`.
fn split_at_matching_paren(text: &str) -> Option<(&str, &str)> {
    let mut depth = 1i32;
    for (i, c) in text.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some((&text[..i], &text[i + 1..]));
                }
            }
            _ => {}
        }
    }
    None
}

/// Given text starting at an opening `{`, return the slice from that `{`
/// through its matching `}` (inclusive).
fn take_matching_braces(text: &str) -> Option<&str> {
    let mut depth = 0i32;
    for (i, c) in text.char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[..=i]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Split a MIR parameter list (e.g. `_1: Tensor, _2: &Tensor`) into
/// [`RawParameter`]s, splitting on top-level commas only (so a type
/// containing its own commas, e.g. a tuple, isn't split incorrectly).
fn parse_parameter_list(list: &str) -> Vec<RawParameter> {
    let mut params = Vec::new();
    let mut depth = 0i32;
    let mut current_start = 0usize;
    let bytes = list.as_bytes();

    let push_segment = |segment: &str, params: &mut Vec<RawParameter>| {
        let segment = segment.trim();
        if segment.is_empty() {
            return;
        }
        if let Some((local_part, ty_part)) = segment.split_once(':') {
            let local_part = local_part.trim().trim_start_matches('_');
            if let Ok(local) = local_part.parse::<u32>() {
                params.push(RawParameter {
                    local,
                    ty: ty_part.trim().to_string(),
                });
            }
        }
    };

    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'<' | b'(' | b'[' => depth += 1,
            b'>' | b')' | b']' => depth -= 1,
            b',' if depth == 0 => {
                push_segment(&list[current_start..i], &mut params);
                current_start = i + 1;
            }
            _ => {}
        }
    }
    push_segment(&list[current_start..], &mut params);
    params
}

fn parse_debug_names(body: &str) -> HashMap<u32, String> {
    let mut names = HashMap::new();
    for line in body.lines() {
        let line = line.trim();
        let Some(rest) = line.strip_prefix("debug ") else {
            continue;
        };
        let Some((name, rest)) = rest.split_once(" => ") else {
            continue;
        };
        let Some(local_str) = rest.trim().strip_suffix(';') else {
            continue;
        };
        // `debug` lines can also reference a projection like `_1.0` for
        // destructured patterns; we only care about plain `_N` locals.
        let local_str = local_str.trim_start_matches('_');
        if let Ok(local) = local_str.parse::<u32>() {
            names.insert(local, name.trim().to_string());
        }
    }
    names
}

fn parse_dropped_locals(body: &str) -> std::collections::HashSet<u32> {
    let mut dropped = std::collections::HashSet::new();
    let mut rest = body;
    while let Some(pos) = rest.find("drop(_") {
        let after = &rest[pos + "drop(_".len()..];
        let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(local) = digits.parse::<u32>() {
            dropped.insert(local);
        }
        rest = &after[digits.len()..];
    }
    dropped
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
// WARNING: This output format is intended for human consumers only
// and is subject to change without notice. Knock yourself out.
fn attention_scores(_1: Tensor, _2: &Tensor) -> Tensor {
    debug q => _1;
    debug k => _2;
    let mut _0: Tensor;
    scope 1 {
    }

    bb0: {
        _3 = &_1;
        _0 = combine(move _3, copy _2) -> [return: bb1, unwind: bb2];
    }

    bb1: {
        drop(_1) -> [return: bb3, unwind: bb2];
    }

    bb2 (cleanup): {
        resume;
    }

    bb3: {
        return;
    }
}

fn another_function(_1: u32) -> u32 {
    bb0: {
        return;
    }
}
"#;

    #[test]
    fn parses_parameters_debug_names_and_drops() {
        let parsed = parse_function(SAMPLE, "attention_scores").expect("function should be found");
        assert_eq!(parsed.parameters.len(), 2);
        assert_eq!(parsed.parameters[0].local, 1);
        assert_eq!(parsed.parameters[0].ty, "Tensor");
        assert!(!parsed.parameters[0].is_reference());
        assert_eq!(parsed.parameters[1].local, 2);
        assert_eq!(parsed.parameters[1].ty, "&Tensor");
        assert!(parsed.parameters[1].is_reference());

        assert_eq!(parsed.debug_names.get(&1), Some(&"q".to_string()));
        assert_eq!(parsed.debug_names.get(&2), Some(&"k".to_string()));

        assert!(parsed.dropped_locals.contains(&1));
        assert!(!parsed.dropped_locals.contains(&2));
    }

    #[test]
    fn only_matches_the_named_function_not_others_in_the_same_file() {
        let parsed = parse_function(SAMPLE, "another_function").expect("function should be found");
        assert_eq!(parsed.parameters.len(), 1);
        assert_eq!(parsed.parameters[0].ty, "u32");
    }

    #[test]
    fn returns_none_for_a_missing_function() {
        assert!(parse_function(SAMPLE, "does_not_exist").is_none());
    }
}
