//! fastbpe: a parallel byte-level BPE *encoder* for Python, via PyO3.
//!
//! It loads the merge table produced by `llm/bpe.py` (the reference
//! implementation) and must produce exactly the same token ids. Training stays
//! in Python; only encoding is hot enough to need native code (billions of
//! tokens for FineWeb-Edu).
//!
//! Algorithm per pre-tokenized piece (identical to `Tokenizer._bpe`):
//! repeatedly find the adjacent pair with the lowest merge rank and replace all
//! of its non-overlapping occurrences, left to right, by the merged id.

use std::cell::RefCell;
use std::collections::HashMap;

use fancy_regex::Regex;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

const CACHE_LIMIT: usize = 1 << 20;

thread_local! {
    /// Per-thread piece -> ids cache (natural text repeats pieces constantly).
    static CACHE: RefCell<FxHashMap<Vec<u8>, Vec<u32>>> = RefCell::new(FxHashMap::default());
}

#[pyclass(module = "fastbpe", frozen)]
struct Encoder {
    /// (left, right) -> (rank, new_id)
    ranks: FxHashMap<(u32, u32), (u32, u32)>,
    byte_ids: [u32; 256],
    pattern: Regex,
    specials: HashMap<String, u32>,
    special_pattern: Option<Regex>,
    /// Unique id so cache entries from different encoders never mix.
    uid: u64,
}

fn merge_pair(ids: &[u32], a: u32, b: u32, new_id: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(ids.len());
    let mut i = 0;
    while i < ids.len() {
        if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
            out.push(new_id);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    out
}

impl Encoder {
    fn bpe_piece(&self, piece: &[u8]) -> Vec<u32> {
        let mut ids: Vec<u32> = piece.iter().map(|&b| self.byte_ids[b as usize]).collect();
        while ids.len() >= 2 {
            let mut best: Option<(u32, u32, usize)> = None; // (rank, new_id, position)
            for i in 0..ids.len() - 1 {
                if let Some(&(rank, new_id)) = self.ranks.get(&(ids[i], ids[i + 1])) {
                    if best.map_or(true, |(r, _, _)| rank < r) {
                        best = Some((rank, new_id, i));
                    }
                }
            }
            match best {
                None => break,
                Some((_, new_id, pos)) => {
                    let (a, b) = (ids[pos], ids[pos + 1]);
                    ids = merge_pair(&ids, a, b, new_id);
                }
            }
        }
        ids
    }

    fn bpe_cached(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.len() == 1 {
            out.push(self.byte_ids[piece[0] as usize]);
            return;
        }
        CACHE.with(|c| {
            let mut cache = c.borrow_mut();
            // key = encoder uid (8 bytes) + piece bytes
            let mut key = Vec::with_capacity(piece.len() + 8);
            key.extend_from_slice(&self.uid.to_le_bytes());
            key.extend_from_slice(piece);
            if let Some(ids) = cache.get(&key) {
                out.extend_from_slice(ids);
                return;
            }
            let ids = self.bpe_piece(piece);
            out.extend_from_slice(&ids);
            if cache.len() >= CACHE_LIMIT {
                cache.clear();
            }
            cache.insert(key, ids);
        });
    }

    fn encode_ordinary_impl(&self, text: &str, out: &mut Vec<u32>) -> Result<(), String> {
        for m in self.pattern.find_iter(text) {
            let m = m.map_err(|e| format!("regex error: {e}"))?;
            self.bpe_cached(m.as_str().as_bytes(), out);
        }
        Ok(())
    }

    fn encode_impl(&self, text: &str, allow_special: bool) -> Result<Vec<u32>, String> {
        let mut out = Vec::with_capacity(text.len() / 3);
        match (&self.special_pattern, allow_special) {
            (Some(sp), true) => {
                let mut last = 0;
                for m in sp.find_iter(text) {
                    let m = m.map_err(|e| format!("regex error: {e}"))?;
                    self.encode_ordinary_impl(&text[last..m.start()], &mut out)?;
                    out.push(self.specials[m.as_str()]);
                    last = m.end();
                }
                self.encode_ordinary_impl(&text[last..], &mut out)?;
            }
            _ => self.encode_ordinary_impl(text, &mut out)?,
        }
        Ok(out)
    }
}

static NEXT_UID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[pymethods]
impl Encoder {
    /// Build from the fields of `llm.bpe.Tokenizer.to_dict()`.
    #[new]
    fn new(
        merges: Vec<(u32, u32, u32)>,
        byte_ids: Vec<u32>,
        pattern: &str,
        special_tokens: HashMap<String, u32>,
    ) -> PyResult<Self> {
        let byte_ids: [u32; 256] = byte_ids
            .try_into()
            .map_err(|_| PyValueError::new_err("byte_ids must have 256 entries"))?;
        let mut ranks = FxHashMap::default();
        for (rank, (a, b, new_id)) in merges.into_iter().enumerate() {
            ranks.insert((a, b), (rank as u32, new_id));
        }
        let pattern = Regex::new(pattern).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let special_pattern = if special_tokens.is_empty() {
            None
        } else {
            let mut names: Vec<&String> = special_tokens.keys().collect();
            names.sort_by(|a, b| b.len().cmp(&a.len()).then(a.cmp(b))); // longest first
            let alt: Vec<String> = names.iter().map(|s| fancy_regex::escape(s).into_owned()).collect();
            Some(Regex::new(&alt.join("|")).map_err(|e| PyValueError::new_err(e.to_string()))?)
        };
        let uid = NEXT_UID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Encoder { ranks, byte_ids, pattern, specials: special_tokens, special_pattern, uid })
    }

    /// Encode text; special-token strings are treated as ordinary text.
    fn encode_ordinary(&self, py: Python<'_>, text: &str) -> PyResult<Vec<u32>> {
        py.allow_threads(|| {
            let mut out = Vec::new();
            self.encode_ordinary_impl(text, &mut out).map(|_| out)
        })
        .map_err(PyRuntimeError::new_err)
    }

    /// Encode text; if `allow_special`, literal special tokens become their ids.
    #[pyo3(signature = (text, allow_special=false))]
    fn encode(&self, py: Python<'_>, text: &str, allow_special: bool) -> PyResult<Vec<u32>> {
        py.allow_threads(|| self.encode_impl(text, allow_special)).map_err(PyRuntimeError::new_err)
    }

    /// Encode many documents in parallel (all cores, GIL released).
    fn encode_batch(&self, py: Python<'_>, texts: Vec<String>) -> PyResult<Vec<Vec<u32>>> {
        py.allow_threads(|| {
            texts.par_iter().map(|t| self.encode_impl(t, false)).collect::<Result<Vec<_>, _>>()
        })
        .map_err(PyRuntimeError::new_err)
    }

    /// Encode documents in parallel into one little-endian uint16 buffer:
    /// `[eot, doc0..., eot, doc1..., ...]` (an EOT *before* each document, the
    /// GPT-2 convention). Load with `np.frombuffer(buf, dtype=np.uint16)`.
    fn encode_batch_u16<'py>(
        &self,
        py: Python<'py>,
        texts: Vec<String>,
        eot_id: u32,
    ) -> PyResult<Bound<'py, PyBytes>> {
        if eot_id > u16::MAX as u32 || self.ranks.values().any(|&(_, id)| id > u16::MAX as u32) {
            return Err(PyValueError::new_err("vocabulary does not fit in uint16"));
        }
        let buf: Vec<u8> = py
            .allow_threads(|| {
                let docs: Result<Vec<Vec<u32>>, String> =
                    texts.par_iter().map(|t| self.encode_impl(t, false)).collect();
                docs.map(|docs| {
                    let n: usize = docs.iter().map(|d| d.len() + 1).sum();
                    let mut buf = Vec::with_capacity(n * 2);
                    for d in docs {
                        buf.extend_from_slice(&(eot_id as u16).to_le_bytes());
                        for id in d {
                            buf.extend_from_slice(&(id as u16).to_le_bytes());
                        }
                    }
                    buf
                })
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(PyBytes::new_bound(py, &buf))
    }
}

#[pymodule]
fn fastbpe(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Encoder>()?;
    Ok(())
}
