//! umT5-XXL of a prompt, as FastTextEncoder (models/text_encoder.py) computes it: the tokens of the prompt, their rows
//! of the token embedding (read in place from Wan's checkpoint), the 24 INT8 blocks from FastTextEncoder's file read
//! row by row without the page cache (FILE_FLAG_NO_BUFFERING, RowFile) into two pinned buffers and two GPU slots,
//! then the last norm, over the prompt's tokens only (their number is a dynamic size of the packages). The output is
//! [1, text_len, 4096] float32 on the GPU, zeros past the prompt's tokens. The
//! slots and buffers exist only while a prompt is encoded; the embeddings of the last prompts are kept.

use std::collections::VecDeque;
use std::fs::File;
use std::path::Path;

use aoti::{DType, Output, Runtime};
#[cfg(feature = "debug-tools")]
use aoti::Tensor;
use tokenizers::Tokenizer;

use crate::config::T5Weights;
use crate::rows::Rows;
use crate::gpu::{DeviceBuffer, Stream, Event};
use crate::manifest::T5 as Spec;
use crate::packages::{self, Loaded};
use crate::video::Result;

const KEEP: usize = 8; // embeddings of the last prompts kept (FastTextEncoder keeps 16)

pub struct T5 {
    spec: Spec,
    text_len: usize,
    dim: usize,
    tokenizer: Tokenizer,
    embedding: memmap2::Mmap,
    block: Loaded,
    last: Loaded,
    kept: VecDeque<(String, Vec<f32>)>,
    /// its blocks' rows: the first on the GPU, the others streamed from the disk, parked between prompts
    rows: Rows,
    prefetch: Option<(f64, f64, usize, std::path::PathBuf, String)>,
    slot_depth: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

/// The prompt as HuggingfaceTokenizer(clean="whitespace") cleans it: whitespace collapsed, ends stripped.
pub fn clean(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

impl T5 {
    pub fn load(spec: &Spec, text_len: usize, dim: usize, runtime: &Runtime, directory: &Path, stream: &Stream,
                weights: &T5Weights) -> Result<T5> {
        let resident = weights.resident(spec.row_bytes, spec.blocks);
        let streamed: Vec<usize> = (resident..spec.blocks).collect();
        let mut rows = Rows::load(&spec.rows, spec.blocks, spec.row_bytes, &streamed, true, stream)?;
        rows.park(stream)?;
        let tokenizer = Tokenizer::from_file(&spec.tokenizer).map_err(|e| format!("{}: {e}", spec.tokenizer.display()))?;
        let file = File::open(&spec.embedding)?;
        let embedding = unsafe { memmap2::Mmap::map(&file)? };
        assert!(embedding.len() as u64 >= spec.embedding_offset + (spec.vocabulary * dim * 2) as u64);
        Ok(T5 {
            spec: spec.clone(),
            text_len,
            dim,
            tokenizer,
            embedding,
            block: packages::load(runtime, directory, "t5_block", stream)?,
            last: packages::load(runtime, directory, "t5_final", stream)?,
            kept: VecDeque::new(),
            rows,
            prefetch: None,
            slot_depth: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(2)),
        })
    }

    pub fn configure_prefetch(&mut self, off: &crate::config::Offloading, reserve: usize, directory: &Path,
        key: String, slot_depth: std::sync::Arc<std::sync::atomic::AtomicUsize>, stream: &Stream) -> Result<()> {
        self.slot_depth = slot_depth;
        self.slot_depth.store(self.rows.slot_counts().1, std::sync::atomic::Ordering::Relaxed);
        if !off.enabled || off.calibration == crate::config::CalibrationPolicy::Disabled { return Ok(()); }
        let path = directory.join("t5-prefetch-calibration.json");
        if off.calibration == crate::config::CalibrationPolicy::IfNeeded {
            if let Ok(text) = std::fs::read_to_string(&path) {
                if let Ok(report) = serde_json::from_str::<serde_json::Value>(&text) {
                    if report["placement_key"].as_str() == Some(key.as_str()) {
                        if let Ok(p) = serde_json::from_value::<crate::prefetch::Candidate>(report["weights"]["chosen"].clone()) {
                            // Admission remains checked by the native allocator; cached timings are not a capacity guarantee.
                            let host_need = p.host.saturating_mul(crate::disk::span(self.spec.row_bytes));
                            let (free, _) = cudarc::driver::result::mem_get_info()?;
                            if p.host > 0 && p.device > 0 && p.device <= self.rows.streamed()
                                && host_need <= crate::budget::available()?.saturating_add(self.rows.pinned_bytes())
                                && p.device.saturating_mul(self.spec.row_bytes).saturating_add(reserve) <= free as usize {
                                self.rows.reconfigure(p.host, p.device, stream)?; self.rows.park(stream)?;
                                self.slot_depth.store(p.device, std::sync::atomic::Ordering::Relaxed);
                                println!("T5 prefetch reused: RAM {} / VRAM {} slots", p.host, p.device);
                                return Ok(());
                            }
                        }
                    }
                }
            }
        }
        self.prefetch = Some((off.copy_spare as f64, off.t5.prefetch_tolerance, reserve, path, key));
        Ok(())
    }

    /// The ids of the prompt's tokens (with the end token), at most text_len - 1 (the packages take no more).
    pub fn tokens(&self, prompt: &str) -> Result<Vec<u32>> {
        let encoding = self.tokenizer.encode(clean(prompt), true).map_err(|e| e.to_string())?;
        let mut ids = encoding.get_ids().to_vec();
        ids.truncate(self.text_len - 1);
        Ok(ids)
    }

    /// The embeddings of `prompt` [1, text_len, dim] float32, into `out` on the GPU.
    pub fn encode(&mut self, prompt: &str, out: &DeviceBuffer, stream: &Stream) -> Result<()> {
        let floats = self.text_len * self.dim;
        assert_eq!(out.bytes, floats * 4);
        if let Some(i) = self.kept.iter().position(|(p, _)| p == prompt) {
            let (p, values) = self.kept.remove(i).unwrap();
            stream.copy_to_device(out.ptr, bytes(&values))?;
            stream.synchronize()?;
            self.kept.push_back((p, values));
            return Ok(());
        }
        let ids = self.tokens(prompt)?;
        let (n, dim) = (ids.len(), self.dim);
        // the rows of the embedding, bfloat16
        let table = &self.embedding[self.spec.embedding_offset as usize..];
        let mut x = vec![0u8; n * dim * 2];
        for (i, &id) in ids.iter().enumerate() {
            let row = id as usize * dim * 2;
            x[i * dim * 2..(i + 1) * dim * 2].copy_from_slice(&table[row..row + dim * 2]);
        }
        let mask = vec![1i64; n];
        let x_device = DeviceBuffer::new(x.len())?;
        stream.copy_to_device(x_device.ptr, &x)?;
        let mask_device = DeviceBuffer::new(n * 8)?;
        stream.copy_to_device(mask_device.ptr, bytes(&mask))?;
        let mask_tensor = mask_device.tensor(0, DType::I64, &[1, n as i64]);
        let mut hidden = x_device.tensor(0, DType::BF16, &[1, n as i64, dim as i64]);

        // the blocks through the rows, as the DiT's: each streamed one copied while the block before it computes
        self.rows.unpark()?;
        self.rows.profile_cpu(self.prefetch.is_some());
        let mut block_times = Vec::new();
        let mut kept_output: Option<Output> = None;
        for b in 0..self.spec.blocks {
            let row = self.rows.row::<false>(b, stream)?;
            let span = if self.prefetch.is_some() { let a = Event::timed()?; let z = Event::timed()?; a.record(stream)?; Some((a,z)) } else { None };
            let next = self.block.run(&[row, hidden, mask_tensor], stream.raw())?.remove(0);
            if let Some((a,z)) = span { z.record(stream)?; block_times.push((a,z)); }
            self.rows.release(b, stream)?;
            hidden = *next;
            kept_output = Some(next);
        }
        let embeddings = self.last.run(&[hidden, mask_tensor], stream.raw())?.remove(0);
        unsafe { cudarc::driver::result::memset_d8_async(out.ptr, 0, floats * 4, stream.0)? };
        stream.copy_on_device(out.ptr, embeddings.data as u64, n * dim * 4)?;
        let mut values = vec![0f32; floats];
        stream.copy_to_host(bytes_mut(&mut values), out.ptr)?;
        stream.synchronize()?;
        drop(kept_output);
        if let Some((spare, tolerance, reserve, path, key)) = self.prefetch.take() {
            let mut costs = block_times.iter().map(|(a,z)| a.elapsed_ms(z)).collect::<std::result::Result<Vec<_>, _>>()?;
            costs.sort_by(f32::total_cmp);
            if !costs.is_empty() && self.rows.streamed() > 0 {
                let read = self.rows.time_read()?;
                let copy = self.rows.time_copy()?;
                let compute = costs[costs.len()/2] as f64 * self.spec.blocks as f64 / self.rows.streamed() as f64;
                let mut report = self.rows.calibrate_schedule(read as f64, copy as f64, compute, spare, 1.0, tolerance, 0.0, reserve, stream)?;
                self.slot_depth.store(self.rows.slot_counts().1, std::sync::atomic::Ordering::Relaxed);
                report["fps_scope"] = serde_json::json!("prompt block-chain throughput; no video FPS interpretation");
                let report = serde_json::json!({"placement_key":key,"weights":report,"objective":"minimum predicted prompt block-chain latency"});
                std::fs::write(path, serde_json::to_vec_pretty(&report)?)?;
                println!("T5 prefetch calibrated: {}", report);
            }
        }
        self.rows.park(stream)?;
        if self.kept.len() >= KEEP {
            self.kept.pop_front();
        }
        self.kept.push_back((prompt.to_owned(), values));
        Ok(())
    }

    pub fn shape(&self) -> [i64; 3] {
        [1, self.text_len as i64, self.dim as i64]
    }

    #[cfg(feature = "debug-tools")]
    pub fn tensor(&self, out: &DeviceBuffer) -> Tensor {
        out.tensor(0, DType::F32, &self.shape())
    }
}

fn bytes<T>(values: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, std::mem::size_of_val(values)) }
}

fn bytes_mut<T>(values: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr() as *mut u8, std::mem::size_of_val(values)) }
}

/// T5 over the packages for a loaded `video`, and the buffer its embeddings go to. The same for the window and the
/// offline mode: the caller loads it once and hands it on.
pub fn load_for(args: &crate::Args, video: &crate::video::Video, runtime: &Runtime, gpu: &crate::gpu::Gpu)
    -> Result<(T5, DeviceBuffer)> {
    crate::stage::enter(crate::stage::Step::T5);
    let spec = video.m.t5.clone().ok_or("mvp1.json has no T5: export it with export_live.py")?;
    let mut t5_weights = args.pipeline.generate.offloading.t5.clone();
    if t5_weights.resident.as_deref() == Some("auto") {
        if video.m.generation_workspace_bytes == 0 {
            return Err("auto T5 residency requires measured generation workspace; re-export packages".into());
        }
        let (free, total) = gpu.memory()?;
        let reserve = args.pipeline.generate.offloading.memory_reserve(total as usize, spec.activation_bytes, spec.row_bytes)?;
        let budget = resident_budget(free as usize, reserve, video.m.generation_workspace_bytes, video.gpu_claim_bytes());
        t5_weights.resident_gib = budget as f64 / (1u64 << 30) as f64;
        println!("auto T5: measured activations {:.0} MiB, resident budget {:.0} MiB",
                 spec.activation_bytes as f64 / 1048576.0, budget as f64 / 1048576.0);
    }
    let mut t5 = T5::load(&spec, video.m.text_len, video.m.text_dim, runtime, &args.packages(), &video.compute,
                      &t5_weights)?;
    let (_, total) = gpu.memory()?;
    let off = &args.pipeline.generate.offloading;
    let reserve = off.margin_bytes(total as usize) + off.activation_bytes(spec.activation_bytes)? + video.m.generation_workspace_bytes;
    let key = crate::config::Placement::key(off, &std::fs::read_to_string(args.packages().join(crate::manifest::MANIFEST))?);
    t5.configure_prefetch(off, reserve, &args.packages(), key, video.t5_slot_depth.clone(), &video.compute)?;
    let embeddings = DeviceBuffer::new(video.m.text_len * video.m.text_dim * 4)?;
    Ok((t5, embeddings))
}

/// GPU bytes T5's resident rows may take: what is free beyond the reserve, the model's workspace and what the
/// calibration may still put on the GPU for the model (T5 runs once per prompt, the model every chunk).
fn resident_budget(free: usize, reserve: usize, workspace: usize, model_claim: usize) -> usize {
    free.saturating_sub(reserve + workspace + model_claim)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t5_gets_only_what_the_dit_will_not_take() {
        const G: usize = 1 << 30;
        // 6 GiB free, 1.5 reserve, 1 workspace: without a DiT claim T5 took 3.5 GiB and pushed weights and KV out
        assert_eq!(resident_budget(6 * G, 3 * G / 2, G, 0), 7 * G / 2);
        assert_eq!(resident_budget(6 * G, 3 * G / 2, G, 3 * G), G / 2);
        assert_eq!(resident_budget(6 * G, 3 * G / 2, G, 5 * G), 0);
    }

    /// T5 through the streamed rows gives the embeddings of FastTextEncoder as before (2-3%, the same prompts as the
    /// reference of live check), twice the same, and between prompts only the rows of its budget stay on the GPU.
    /// Needs the GPU and artifacts/live/480x864: cargo test -- --ignored
    #[test]
    #[ignore]
    fn t5_through_the_rows_gives_the_embeddings_of_fast_text_encoder() {
        static GPU: std::sync::OnceLock<crate::gpu::Gpu> = std::sync::OnceLock::new();
        let operators: Vec<std::path::PathBuf> = ["live_w4a4", "live_sage"].iter()
            .map(|n| crate::root().join("ops").join("build").join(format!("{n}.dll"))).collect();
        let runtime = aoti::Runtime::load(&aoti::Runtime::default_torch_lib(), &operators).unwrap();
        GPU.get_or_init(|| crate::gpu::Gpu::new().unwrap()).bind().unwrap();
        let directory = crate::root().join("artifacts/live/512x928");
        let m = crate::manifest::Manifest::read(&directory).unwrap();
        let stream = Stream::new().unwrap();
        let free = || cudarc::driver::result::mem_get_info().unwrap().0;
        let before = free();
        let mut t5 = T5::load(m.t5.as_ref().unwrap(), m.text_len, m.text_dim, &runtime, &directory, &stream,
                              &T5Weights::default()).unwrap();
        let taken = before.saturating_sub(free());
        let row = m.t5.as_ref().unwrap().row_bytes;
        println!("T5 between prompts on the GPU: {:.0} MB (a row is {:.0} MB)", taken as f64 / 1e6, row as f64 / 1e6);
        let budget = T5Weights::default();
        let resident = budget.resident(row, m.t5.as_ref().unwrap().blocks);
        assert!(resident > 0);
        assert!(taken >= resident * row && taken < resident * row + row,
                "{taken} bytes of T5 on the GPU between prompts, {resident} rows of {row} in its budget");
        let file = std::fs::File::open(crate::root().join("artifacts/live/480x864/reference.safetensors")).unwrap();
        let map = unsafe { memmap2::Mmap::map(&file).unwrap() };
        let r = safetensors::SafeTensors::deserialize(&map).unwrap();
        let (_, meta) = safetensors::SafeTensors::read_metadata(&map).unwrap();
        let prompts: std::collections::HashMap<String, String> =
            serde_json::from_str(&meta.metadata().as_ref().unwrap()["prompts"]).unwrap();
        let out = DeviceBuffer::new(m.text_len * m.text_dim * 4).unwrap();
        for name in ["A", "C"] {
            let mut got = Vec::new();
            for _ in 0..2 {
                t5.kept.clear(); // computed each time, not taken from the kept embeddings
                t5.encode(&prompts[name], &out, &stream).unwrap();
                let mut host = vec![0u8; out.bytes];
                stream.copy_to_host(&mut host, out.ptr).unwrap();
                stream.synchronize().unwrap();
                got.push(host);
            }
            assert!(got[0] == got[1], "{name}: the same prompt twice, other embeddings");
            let floats = |b: &[u8]| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
            let (a, b) = (floats(&got[0]), floats(r.tensor(&format!("embedding_{name}")).unwrap().data()));
            let d: f64 = a.iter().zip(&b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
            let n: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
            println!("{name}: relative L2 to FastTextEncoder {:.2e}", (d / n).sqrt());
            assert!((d / n).sqrt() < 0.05, "{name}");
        }
        assert!(free() + 2 * row >= before - taken, "T5's slots are given back between prompts");
    }

    #[test]
    fn whitespace_as_the_reference_cleans_it() {
        assert_eq!(clean("  a fox\n\t walks  "), "a fox walks");
    }

    /// The ids of HuggingfaceTokenizer(clean="whitespace") of Wan's reference for the same prompts.
    #[test]
    fn tokens_as_the_reference_gives_them() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../checkpoints/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(path).unwrap();
        let ids = |p: &str| tokenizer.encode(clean(p), true).unwrap().get_ids().to_vec();
        assert_eq!(ids("A lone oak tree on a grassy hill sways in the wind"),
                   [320, 273, 34074, 316, 1263, 37703, 369, 289, 70279, 313, 71169, 382, 50386, 301, 312, 15854, 1]);
        assert_eq!(ids("The scene transitions. Snow starts to fall on the oak tree"),
                   [517, 26866, 44295, 281, 274, 27726, 62241, 315, 5923, 369, 312, 316, 1263, 37703, 1]);
        assert_eq!(ids("  Лиса  в снегу, ночь\n"), [122680, 351, 327, 74766, 407, 275, 81334, 1]);
    }
}
