//! The video, chunk by chunk: causal.Stream of the preset longlive2 over the packages of export_live.py.
//!
//! A chunk is the sampler's two steps (each a pass of the model at timesteps 999 and 833, then x - c flow) and a
//! pass at t = 0 that writes the clean chunk into the caches, then the commit of the ring. The prompt changes
//! between chunks in one of three ways (live_protocol::Cut). Of causal.Stream only what Live runs is here: the
//! sampler UniPC with 2 steps (two linear steps, export_live.causal_unipc), positions in the video, cross-attention
//! keys and values once per prompt, and of the ways to change the prompt swap, shot and new.

use std::path::Path;

use aoti::{DType, Output, Runtime, Tensor};
use live_protocol::Cut;
use rand::SeedableRng;
use rand_distr::Distribution;

use crate::cache::{Buffers, Format, Offloaded, Ring, Write};
use crate::gpu::{DeviceBuffer, Event, PinnedBuffer, Stream};

const SCALAR: usize = 256;
use crate::config::{choose, greedy_vram, Offloading, Placement, Policy, Resource, Tier, Times};
use crate::manifest::Manifest;
use crate::packages::{self, Loaded};
use crate::rows::{spread, Rows};

fn cache_format(m: &Manifest) -> Format {
    match m.kernels.kv_cache.as_str() {
        "bfloat16" => Format::Bf16,
        "fp8_e4m3fn" => Format::Fp8,
        _ => unreachable!("manifest kernels were validated before allocation"),
    }
}

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;

struct Packages {
    text: Loaded,
    cross: Loaded,
    pre: Loaded,
    blocks: Vec<Loaded>,
    post: Loaded,
    decoder: Loaded,
}

/// What the calibration may decide: GPU bytes to leave free, the spare of copies, the resources it may offload.
#[derive(Clone, Copy)]
struct Calibrating {
    reserve: usize,
    /// what must stay free on the GPU whatever the margin: T5's slots and activations
    spare: f32,
    /// frames per second the schedule may give up for fewer slots
    fps_tolerance: f64,
    weights: bool,
    kv: bool,
}

/// The KV caches of the blocks: on the GPU, or offloaded to pinned RAM.
enum Kv {
    Resident(Vec<Buffers>),
    Offloaded(Offloaded),
}

/// The calibration of the offloading (Video::calibrate): armed at load, measuring during the first pass with a full
/// cache, applied at the start of the next chunk.
enum Calibration {
    Off,
    Armed(Calibrating),
    /// the blocks' times and the pass's of the first pass with a full cache, every resource offloaded
    Measuring(Vec<(Event, Event)>, (Event, Event), Calibrating),
    /// the trial of the KV cache, with the weights already placed: a pass with the cache offloaded (None), then one
    /// with it on the GPU (Some: the offloaded pass's milliseconds)
    Trial(Option<f32>),
    TrialMeasuring((Event, Event), Option<f32>),
    Done,
}

pub struct Video {
    pub t5_slot_depth: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    last_chunk_started: Option<std::time::Instant>,
    observed_chunk_s: Option<f64>,
    pub m: Manifest,
    runtime: Runtime,
    p: Packages,
    rows: Rows,
    kv: Kv,
    pub ring: Ring,
    cross: Vec<Vec<Output>>,
    /// the time pairs of RoPE, [2, positions, pairs] float32, as export_live.py wrote them
    time_rope: Vec<f32>,
    time_rows: DeviceBuffer,
    /// the height and width RoPE table [2, hw_rows, hw_pairs] float32 (rope.rs), an input of every block package that
    /// takes it (manifest hw_rows > 0); set by set_hw_rope before the first chunk
    hw_rope: Option<DeviceBuffer>,
    /// block sparsity only (kernels.sparse): the frame mask of the chunk's attention, int32 per 64 keys of the cache
    /// buffer (Ring::allowed_key_blocks), an input of every block package
    key_blocks: Option<DeviceBuffer>,
    /// cache_write clean_pass_sink: the frame mask of the pass at t = 0 (the sink and the chunk only)
    key_blocks_write: Option<DeviceBuffer>,
    /// t and c of the packages, one float32 each, SCALAR bytes apart: a package takes its inputs 16-byte aligned (an
    /// input off that is copied by AOTInductor first, with a warning on every call)
    scalars: DeviceBuffer,
    /// the pixels of the chunk being decoded, page-locked so that the copies are asynchronous
    pixels: PinnedBuffer,
    /// recorded after the last copy of the chunk being decoded; (offset, frames) of each latent frame's pixels
    decoded: Event,
    pending: Vec<(usize, usize)>,
    calibration: Calibration,
    /// where and under which key the calibration's placement is kept
    placement: (std::path::PathBuf, String),
    noise: DeviceBuffer,
    latent: DeviceBuffer,
    memory: Vec<Output>,
    zeros: Vec<DeviceBuffer>,
    trim: usize,
    /// latent frame of the next chunk in the video
    pub start: usize,
    offloading: Offloading,
    reserve: usize,
    rope_offset: usize,
    pin_next: bool,
    rng: rand::rngs::StdRng,
    pub compute: Stream,
    /// the descent in resolution (generate.descent, debug "descent"): lambda in the rows, the probe, the metrics
    descent: Option<Descent>,
    /// debug kv_write: the last step's keys and values against the pass at t = 0, per block (kvwrite.rs)
    kv_write: Option<crate::kvwrite::Report>,
    /// generate.cache_write: where a chunk's keys and values come from (chunk_passes)
    cache_write: crate::config::CacheWrite,
    /// generate.kv_probe: timesteps of the probe passes, their noise (its own generator: the video's noise stays as it
    /// is) and the latent they read
    kv_probe: Vec<f64>,
    probe_rng: rand::rngs::StdRng,
    probe_x: Option<DeviceBuffer>,
}

/// A pass of the model in a chunk: a step of the sampler (`write`: its keys and values are the ones the chunk keeps), or
/// the pass at t = 0 over the clean chunk that writes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassKind { Sample { step: usize, write: bool }, Clean }

/// The passes of a chunk of `steps` sampler steps under generate.cache_write.
pub fn chunk_passes(steps: usize, mode: crate::config::CacheWrite) -> Vec<PassKind> {
    let last = matches!(mode, crate::config::CacheWrite::LastStep); // CleanPassSink: the same passes, a narrower mask
    let mut passes: Vec<PassKind> = (0..steps).map(|step| PassKind::Sample { step, write: last && step + 1 == steps }).collect();
    if !last { passes.push(PassKind::Clean); }
    passes
}

/// lambda over norm_q of every block's row and the metrics of the first chunk (descent.rs).
pub struct Descent {
    pub lambda: Vec<Vec<f64>>,
    /// lambda * norm_q.weight of every block, bfloat16, `bytes` apart, written at `offset` of the block's row
    patch: Option<(DeviceBuffer, usize, usize)>,
    /// the probe package and the queries it is measured at, when the metrics are on
    probe: Option<(Loaded, Vec<usize>)>,
    /// the native latent's height and width when the noise is the native size's one resized (noise native_resized)
    native_noise: Option<(usize, usize, bool)>,
    pub report: crate::descent::Report,
}

impl Descent {
    /// whether the metrics are on (the probe is loaded)
    pub fn measures(&self) -> bool { self.probe.is_some() }
}

fn f32_bytes(values: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4) }
}

/// Key blocks of the cache buffer, [max_tokens + chunk] tokens in Sage's blocks of 64: the frame mask's length.
fn key_blocks(m: &Manifest) -> usize {
    (m.max_tokens + m.chunk_tokens).div_ceil(64)
}

impl Video {
    /// `offloading` (configs/mvp1.json): which resources are offloaded, and whether the calibration chooses which of
    /// them stay so (Video::calibrate) or they stay as configured.
    /// The placement a calibration of the same configuration and packages left in <directory>/calibration.json is
    /// reused with calibration=if_needed; calibration=always measures again.
    pub fn load(directory: &Path, mut m: Manifest, runtime: Runtime, seed: u64, offloading: &Offloading)
        -> Result<Video> {
        let key = Placement::key(offloading, &std::fs::read_to_string(directory.join(crate::manifest::MANIFEST))?);
        let calibrates = offloading.enabled && offloading.calibration != crate::config::CalibrationPolicy::Disabled;
        let kept = if calibrates && offloading.calibration == crate::config::CalibrationPolicy::IfNeeded { Placement::read(directory, &key) } else { None };
        let (mut weights, mut kv_tier) = match &kept {
            Some(p) => (p.weights, p.kv),
            None => (offloading.initial(Resource::BlockWeights), offloading.initial(Resource::KvCache)),
        };
        let [host_slots, device_slots] = kept.as_ref().map_or([2, 2], |p| p.weight_slots);
        m.stream_blocks = match (&kept, weights) {
            (_, Tier::Vram) => 0,
            (Some(p), Tier::Ram | Tier::Disk) => p.rows_streamed,
            _ => m.blocks,
        };
        if let Some(p) = &kept {
            println!("offloading as calibrated before ({}): weights {:?} ({} streamed), KV cache {:?}",
                     directory.join("calibration.json").display(), p.weights, p.rows_streamed, p.kv);
        }
        // left free on the GPU when rows stay there: the margin, T5's two row slots and its activations
        let t5_slots = 2 * m.t5.as_ref().map_or(0, |t| t.row_bytes);
        let (_, total) = cudarc::driver::result::mem_get_info()?;
        let measured = m.t5.as_ref().map_or(0, |t| t.activation_bytes);
        let reserve = offloading.memory_reserve(total, measured, t5_slots / 2)?;
        let calibrate = (calibrates && kept.is_none()).then(|| Calibrating {
            reserve,
            spare: offloading.copy_spare,
            fps_tolerance: offloading.prefetch_fps_tolerance,
            weights: offloading.calibrates(Resource::BlockWeights),
            kv: offloading.calibrates(Resource::KvCache),
        });
        let compute = Stream::new()?;
        let package = |name: &str| packages::load(&runtime, directory, name, &compute);
        let p = Packages {
            text: { let mut t = package("text")?; t.park(&compute)?; t },
            cross: package("cross")?,
            pre: package("pre")?,
            blocks: (0..m.block_steps).map(|k| package(&format!("block_{k}"))).collect::<Result<_>>()?,
            post: package("post")?,
            decoder: package("decoder")?,
        };
        let tokens = m.max_tokens + m.chunk_tokens;
        let kv_bytes = cache_format(&m).bytes(tokens, m.heads, m.head_dim);
        let pending_host = 4 * m.chunk * m.height * m.width * 3 + t5_slots;
        let headroom = crate::budget::available()?.saturating_sub(pending_host);
        let (free, _) = cudarc::driver::result::mem_get_info()?;
        let host_rows_bytes = |tier, count| match tier {
            Tier::Disk => host_slots * crate::disk::span(m.row_bytes),
            Tier::Ram => count * m.row_bytes,
            _ => 0,
        };
        let weight_host = host_rows_bytes(weights, m.stream_blocks);
        let minimum_weight_host = if offloading.tier(Resource::BlockWeights) == Tier::Auto {
            weight_host.min(host_rows_bytes(Tier::Disk, m.blocks))
        } else { weight_host };
        let ram_required = (kv_bytes * m.blocks).saturating_add(minimum_weight_host);
        // on the GPU beside the two slots of streamed rows at least
        let vram_fits = crate::budget::fits(free, m.blocks * kv_bytes + device_slots * m.row_bytes, reserve + m.generation_workspace_bytes);
        if kv_tier == Tier::Ram && ram_required > headroom && offloading.tier(Resource::KvCache) != Tier::Auto {
            return Err("explicit RAM KV exceeds RAM budget; choose auto or disk".into());
        }
        kv_tier = crate::config::kv_tier_with_ram_budget(offloading.tier(Resource::KvCache), kv_tier,
                                                       headroom, ram_required, vram_fits)?;
        let kv_host = if kv_tier == Tier::Ram { m.blocks * kv_bytes } else if kv_tier == Tier::Disk { 2 * kv_bytes } else { 0 };
        if weights == Tier::Ram && m.stream_blocks * m.row_bytes > headroom.saturating_sub(kv_host) {
            if offloading.tier(Resource::BlockWeights) == Tier::Auto { weights = Tier::Disk; }
            else { return Err("explicit RAM weights exceed RAM budget; choose auto or disk".into()); }
        }
        let gpu_rows = (m.blocks - m.stream_blocks + device_slots) * m.row_bytes;
        let gpu_kv = if kv_tier == Tier::Vram { m.blocks * kv_bytes } else { 2 * kv_bytes };
        if !crate::budget::fits(free, gpu_rows + gpu_kv, reserve + m.generation_workspace_bytes) {
            if offloading.tier(Resource::BlockWeights) == Tier::Auto { weights = Tier::Disk; m.stream_blocks = m.blocks; }
            // the weights now take two slots only; the cache stays in memory, never on the disk under "auto"
            let vram_fits = crate::budget::fits(free, m.blocks * kv_bytes + device_slots * m.row_bytes, reserve + m.generation_workspace_bytes);
            let ram_required = (kv_bytes * m.blocks).saturating_add(host_rows_bytes(weights, m.stream_blocks));
            kv_tier = crate::config::kv_tier_with_ram_budget(offloading.tier(Resource::KvCache), kv_tier,
                                                           headroom, ram_required, vram_fits)?;
        }
        let host_kv = match kv_tier { Tier::Ram => m.blocks * kv_bytes, Tier::Disk => 2 * kv_bytes, _ => 0 };
        let host_rows = host_rows_bytes(weights, m.stream_blocks);
        crate::cache::check_host_capacity(host_kv + host_rows + pending_host, crate::budget::available()?)?;
        let rows = Rows::load_with_slots(&m.pack, m.blocks, m.row_bytes, &spread(m.blocks, m.stream_blocks), weights == Tier::Disk, &compute, host_slots, device_slots)?;
        let kv = match kv_tier {
            Tier::Ram => Kv::Offloaded(Offloaded::new(m.blocks, tokens, m.heads, m.head_dim, cache_format(&m), &compute)?),
            Tier::Disk => Kv::Offloaded(Offloaded::new_disk(m.blocks, tokens, m.heads, m.head_dim, cache_format(&m), &compute)?),
            _ => {
                let (free, _) = cudarc::driver::result::mem_get_info()?;
                if !crate::budget::fits(free, m.blocks * kv_bytes, reserve + m.generation_workspace_bytes) {
                    return Err("resident KV exceeds VRAM budget including workspace and reserve".into());
                }
                Kv::Resident((0..m.blocks).map(|_| Buffers::new(tokens, m.heads, m.head_dim, cache_format(&m), &compute)).collect::<Result<_>>()?)
            }
        };
        let bytes = std::fs::read(directory.join("time_rope.bin"))?;
        let time_rope: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        assert_eq!(time_rope.len(), 2 * m.positions * m.time_pairs);
        let latent_bytes = m.latent.iter().product::<usize>() * 4;
        let zeros = m.decoder_memory.iter()
            .map(|shape| DeviceBuffer::zeroed(shape.iter().product::<i64>() as usize * 2, &compute))
            .collect::<std::result::Result<_, _>>()?;
        Ok(Video {
            t5_slot_depth: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(2)),
            last_chunk_started: None,
            observed_chunk_s: None,
            ring: Ring::new(m.max_tokens, m.sink_tokens, m.chunk, m.tokens_per_frame),
            time_rows: DeviceBuffer::new(2 * m.chunk * m.time_pairs * 4)?,
            hw_rope: None,
            key_blocks: match m.kernels.block_sparsity() {
                Some(_) => Some(DeviceBuffer::new(key_blocks(&m) * 4)?),
                None => None,
            },
            key_blocks_write: match m.kernels.block_sparsity() {
                Some(_) => Some(DeviceBuffer::new(key_blocks(&m) * 4)?),
                None => None,
            },
            scalars: DeviceBuffer::new(2 * SCALAR)?,
            pixels: PinnedBuffer::new(4 * m.chunk * m.height * m.width * 3)?,
            decoded: Event::new()?,
            pending: Vec::new(),
            calibration: match calibrate { Some(c) => Calibration::Armed(c), None => Calibration::Off },
            placement: (directory.to_path_buf(), key),
            noise: DeviceBuffer::new(latent_bytes)?,
            latent: DeviceBuffer::new(latent_bytes / m.chunk)?,
            trim: m.decoder_trim,
            m,
            runtime,
            p,
            rows,
            kv,
            cross: Vec::new(),
            time_rope,
            memory: Vec::new(),
            zeros,
            start: 0,
            offloading: offloading.clone(),
            reserve,
            rope_offset: 0,
            pin_next: false,
            rng: rand::rngs::StdRng::seed_from_u64(seed),
            compute,
            descent: None,
            kv_write: None,
            cache_write: crate::config::CacheWrite::CleanPass,
            kv_probe: Vec::new(),
            probe_rng: rand::rngs::StdRng::seed_from_u64(seed ^ 0x6b76_7072_6f62_65),
            probe_x: None,
        })
    }

    /// The descent's knobs and metrics: lambda written over norm_q of the rows on the GPU (no new export), the
    /// sampler of another shift (checked against the packages' `packaged` one), the probe package for the metrics.
    pub fn set_descent(&mut self, directory: &Path, config: Option<&crate::config::Descent>, sampling: &crate::config::GenerateSampling,
                       packaged: f64, metrics: bool, seed: u64) -> Result<()> {
        use crate::descent;
        let native_noise = sampling.noise.native_grid()?;
        let shift = sampling.schedule.timestep_shift;
        if config.is_none() && !metrics && native_noise.is_none() && shift.is_none() { return Ok(()); }
        let one = serde_json::json!(1.0);
        let lambda = descent::lambda_table(config.map_or(&one, |c| &c.attn_logit_scale), self.m.blocks, self.m.heads)?;
        let patch = if lambda.iter().flatten().all(|v| *v == 1.0) { None } else {
            let layout_path = { let mut p = self.m.pack.clone().into_os_string(); p.push(".json"); std::path::PathBuf::from(p) };
            let layout: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&layout_path)?)?;
            let (offset, bytes) = descent::norm_q_slice(&layout)?;
            let mut file = std::fs::File::open(&self.m.pack)?;
            let mut all = Vec::with_capacity(self.m.blocks * bytes);
            for (b, heads) in lambda.iter().enumerate() {
                use std::io::{Read, Seek};
                let mut original = vec![0u8; bytes];
                file.seek(std::io::SeekFrom::Start((b * self.m.row_bytes + offset) as u64))?;
                file.read_exact(&mut original)?;
                all.extend(descent::scaled_norm(&original, heads));
            }
            let buffer = DeviceBuffer::new(all.len())?;
            self.compute.copy_to_device(buffer.ptr, &all)?;
            self.compute.synchronize()?;
            println!("descent: attn_logit_scale over norm_q of the rows, mean {:.4}",
                     lambda.iter().flatten().sum::<f64>() / (self.m.blocks * self.m.heads) as f64);
            Some((buffer, offset, bytes))
        };
        if let Some(shift) = shift {
            let (t, c) = descent::sampler(&self.m.timesteps, &self.m.sampler, packaged, Some(shift))?;
            println!("descent: timestep_shift {shift} instead of {packaged}: timesteps {t:?}, coefficients {c:?}");
            (self.m.timesteps, self.m.sampler) = (t, c);
        }
        let probe = if metrics {
            if !directory.join("probe.pt2").exists() {
                return Err(format!("{}: no probe package (debug descent): export these packages again", directory.display()).into());
            }
            Some((packages::load(&self.runtime, directory, "probe", &self.compute)?,
                  descent::sample_queries(self.m.chunk_tokens, descent::QUERIES, seed)))
        } else { None };
        let [_, f, h, w] = self.m.latent;
        let report = descent::Report { grid: Some(descent::Grid { frames: f, height: h / 2, width: w / 2 }), ..Default::default() };
        if let Some((h, w, _)) = native_noise { println!("descent: noise of the native latent {h}x{w} resized to {}x{}", self.m.latent[2], self.m.latent[3]); }
        self.descent = Some(Descent { lambda, patch, probe, native_noise, report });
        Ok(())
    }

    pub fn descent(&self) -> Option<&Descent> { self.descent.as_ref() }

    /// Configure cache writes and the optional comparison of each block's keys and values.
    pub fn set_kv_cache_write(&mut self, mode: crate::config::CacheWrite, debug: &crate::config::DebugSelection,
                              probe: &[f64]) -> Result<()> {
        let on = debug.includes(crate::config::DebugTool::KvWrite);
        if on && !matches!(self.kv, Kv::Resident(_)) {
            return Err("debug kv_write needs the KV cache on the GPU (offloading.resources.kv_cache vram)".into());
        }
        let probe_x = if on && !probe.is_empty() {
            Some(DeviceBuffer::zeroed(self.m.latent.iter().product::<usize>() * 4, &self.compute)?)
        } else {
            None
        };
        self.kv_write = on.then(|| crate::kvwrite::Report::new(self.m.blocks));
        self.kv_probe = if on { probe.to_vec() } else { Vec::new() };
        self.probe_x = probe_x;
        self.cache_write = mode;
        Ok(())
    }
    pub fn kv_write(&self) -> Option<&crate::kvwrite::Report> { self.kv_write.as_ref() }

    fn read_chunk_kv(&self, at: usize) -> Result<Option<Vec<(Vec<u8>, Vec<f32>, Vec<u8>, Vec<f32>)>>> {
        let (Some(_), Kv::Resident(caches)) = (&self.kv_write, &self.kv) else { return Ok(None) };
        let tokens: Vec<usize> = crate::kvwrite::sample(self.m.chunk_tokens).into_iter().map(|i| at + i).collect();
        Ok(Some(caches.iter().map(|c| c.read_tokens(&tokens, &self.compute)).collect::<Result<Vec<_>>>()?))
    }

    /// The attention of a block over the chunk, from the probe on the block's row and inputs.
    fn measure_attention(&self, probe: &Loaded, queries: &[usize], row: Tensor, tokens: Tensor, e0: Tensor, time: Tensor, hw: Option<Tensor>)
        -> Result<Vec<Vec<crate::descent::Stat>>> {
        let mut inputs = vec![row, tokens, e0, time];
        inputs.extend(hw);
        let out = probe.run(&inputs, self.compute.raw())?;
        let (q, k) = (self.host_bf16(&out[0])?, self.host_bf16(&out[1])?);
        let [_, f, h, w] = self.m.latent;
        Ok(crate::descent::attention(&q, &k, self.m.heads, self.m.head_dim,
            crate::descent::Grid { frames: f, height: h / 2, width: w / 2 }, queries, &crate::descent::MULTIPLIERS))
    }

    /// A bfloat16 tensor on the GPU as float32 on the host, after the compute stream's work on it.
    fn host_bf16(&self, t: &Tensor) -> Result<Vec<f32>> {
        let mut bytes = vec![0u8; t.bytes()];
        self.compute.synchronize()?;
        self.compute.copy_to_host(&mut bytes, t.data as u64)?;
        self.compute.synchronize()?;
        Ok(crate::descent::bf16_bytes_to_f32(&bytes))
    }

    pub fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    /// The calibration of the offloading: as little memory as there can be without losing speed. It takes the times
    /// of a pass with the cache full (the slowest blocks) and every block streamed. A streamed row is copied while
    /// the blocks before it compute: with k of the n blocks streamed and spread evenly, a copy has n / k blocks' time
    /// to hide behind, so k = n t_block / t_copy (a tenth to spare) is the most that can be streamed without waiting,
    /// and only the other blocks get rows on the GPU for good. Those are capped by the room the GPU has, `reserve`
    /// bytes left free.
    fn calibrate(&mut self, times: Vec<(Event, Event)>, whole: (Event, Event), mut c: Calibrating) -> Result<()> {
        c.reserve = self.reserve;
        self.compute.synchronize()?;
        let measured_pass_ms = whole.0.elapsed_ms(&whole.1)?;
        let mut blocks: Vec<f32> = times.iter().map(|(a, b)| a.elapsed_ms(b)).collect::<std::result::Result<_, _>>()?;
        blocks.sort_by(f32::total_cmp);
        let block = blocks[blocks.len() / 2];
        // the times of copies taken alone: the cache's own copies would share the bus
        if let Kv::Offloaded(o) = &self.kv {
            o.synchronize()?;
        }
        let row = self.rows.time_copy()?;
        let n = self.m.blocks;
        let kv_ms = match &self.kv { Kv::Offloaded(o) => o.time_copy()?, _ => 0.0 };
        let read = self.rows.time_read()?;
        let times = Times { block_ms: block, row_copy_ms: row, row_read_ms: read, kv_copy_ms: kv_ms };
        let (mut kv_tier, mut weights_tier, mut rows) = choose(n, &times, c.spare, c.kv && !matches!(&self.kv, Kv::Offloaded(o) if o.is_disk()), c.weights);
        let (free, _) = cudarc::driver::result::mem_get_info()?;
        let resident_bytes = n * cache_format(&self.m).bytes(self.m.max_tokens + self.m.chunk_tokens, self.m.heads, self.m.head_dim);
        let greedy = self.offloading.policy == Policy::GreedyVram;
        if greedy {
            // greedy_vram: the cache on the GPU if it fits, then as many rows for good as fit, the rest streamed from
            // RAM (or the disk when RAM is short); the moves below are the same as greedy_ram's
            let kv_in_ram = matches!(&self.kv, Kv::Offloaded(o) if !o.is_disk());
            let room = free.saturating_sub(c.reserve + self.m.generation_workspace_bytes);
            let ram = crate::budget::available()? + if kv_in_ram { resident_bytes } else { 0 };
            let (_, slots) = self.rows.slot_counts();
            // the cache was placed at load (on the GPU if it fitted); here it is moved only if it is in RAM and now fits
            let kv_need = if matches!(&self.kv, Kv::Resident(_)) { 0 } else if c.kv && kv_in_ram { resident_bytes } else { usize::MAX };
            let g = greedy_vram(n, room, kv_need, self.m.row_bytes, slots, ram);
            if c.kv { kv_tier = g.kv; }
            if c.weights { weights_tier = Tier::Ram; rows = n - g.resident; }
            println!("greedy_vram: room {:.2} GiB, KV {:?}, {} of {n} rows for good, the rest from {:?}",
                     room as f64 / (1u64 << 30) as f64, g.kv, g.resident, g.streamed_from);
        }
        if kv_tier == Tier::Vram && crate::budget::fits(free, resident_bytes, c.reserve + self.m.generation_workspace_bytes)
            && matches!(&self.kv, Kv::Offloaded(o) if !o.is_disk()) {
            if let Kv::Offloaded(_) = self.kv {
                let Kv::Offloaded(o) = std::mem::replace(&mut self.kv, Kv::Resident(Vec::new())) else { unreachable!() };
                self.kv = Kv::Resident(o.into_resident(&self.compute)?);
            }
        }
        // A VRAM recommendation may be rejected by capacity. Keep charging KV
        // transfer time when it actually remains offloaded (also for disk staging).
        if !greedy && c.weights && kv_tier != Tier::Ram && matches!(&self.kv, Kv::Offloaded(_)) {
            let remaining = Times { block_ms: (block - c.spare * kv_ms).max(0.0), ..times };
            let (_, tier, count) = choose(n, &remaining, c.spare, false, true);
            weights_tier = tier; rows = count;
        }
        let mut note = "";
        let weights_where = match weights_tier {
            Tier::Disk => {
                self.rows.to_disk(&self.compute)?;
                "from the disk".to_string()
            }
            Tier::Ram | Tier::Vram => {
                let (free, _) = cudarc::driver::result::mem_get_info()?;
                let fit = free.saturating_sub(c.reserve + self.m.generation_workspace_bytes) / self.m.row_bytes; // rows the GPU still has room for
                let streamed = self.rows.streamed();
                let keep = rows.min(streamed).max(streamed.saturating_sub(fit));
                if keep < streamed {
                    self.rows.keep_on_device(&spread(n, keep), &self.compute)?;
                    self.m.stream_blocks = keep;
                }
                if keep * self.m.row_bytes <= crate::budget::available()? {
                    self.rows.to_ram(&self.compute)?;
                }
                if keep > rows {
                    note = ", fewer on the GPU than needed: it has no room";
                }
                format!("{keep} of {n} from {}", if self.rows.on_disk() { "disk" } else { "RAM" })
            }
            Tier::Auto => "as configured".to_string(),
        };
        // the copies hide by the times, but they can still slow the blocks down (they share the GPU's memory): with
        // the weights placed, a pass with the cache offloaded and one with it on the GPU (if there is room) are
        // compared, and it stays offloaded only if it costs no more than a percent (decide_kv)
        if matches!((kv_tier, &self.kv), (Tier::Ram, Kv::Offloaded(o)) if !o.is_disk()) {
            let (free, _) = cudarc::driver::result::mem_get_info()?;
            let resident = self.m.blocks * cache_format(&self.m).bytes(self.m.max_tokens + self.m.chunk_tokens, self.m.heads,
                                                                 self.m.head_dim);
            if crate::budget::fits(free, resident, c.reserve + self.m.generation_workspace_bytes) {
                self.calibration = Calibration::Trial(None);
            }
        }
        let kv_where = match (kv_tier, &self.kv) {
            (_, Kv::Offloaded(_)) if matches!(self.calibration, Calibration::Trial(_)) => "in RAM, on trial against the GPU",
            (_, Kv::Offloaded(o)) if o.is_disk() => "on disk",
            (_, Kv::Offloaded(_)) => "in RAM",
            (_, Kv::Resident(_)) => "on the GPU",
        };
        let passes = (self.m.timesteps.len() + 1) as f64;
        let fixed_per_pass = self.observed_chunk_s.map_or(0.0, |s| (s - measured_pass_ms as f64 * passes / 1000.0).max(0.0) / passes);
        let report = self.rows.calibrate_schedule(read as f64, row as f64,
            block as f64 * self.m.blocks as f64 / self.rows.streamed().max(1) as f64,
            c.spare as f64, (4 * self.m.chunk) as f64 / passes, c.fps_tolerance, fixed_per_pass,
            c.reserve + self.m.generation_workspace_bytes, &self.compute)?;
        let report = serde_json::json!({"placement_key":self.placement.1,"measured_baseline_pass_ms":measured_pass_ms,"observed_baseline_chunk_s":self.observed_chunk_s,"weights":report});
        std::fs::write(self.placement.0.join("prefetch-calibration.json"), serde_json::to_vec_pretty(&report)?)?;
        println!("prefetch calibrated: {}", report);
        println!("offloading calibrated: block {block:.1} ms, row copy {row:.1} ms, row read from the disk {read:.1} ms, \
                  cache copy {kv_ms:.1} ms; weights {weights_where}, KV cache {kv_where}{note}");
        if !matches!(self.calibration, Calibration::Trial(_)) {
            self.calibration = Calibration::Done;
            self.keep_placement()?;
        }
        Ok(())
    }

    /// The calibration is done: where it put every resource, for the next run (calibration.json).
    fn keep_placement(&self) -> Result<()> {
        let weights = if self.rows.on_disk() {
            Tier::Disk
        } else if self.rows.streamed() > 0 {
            Tier::Ram
        } else {
            Tier::Vram
        };
        let kv = match self.kv { Kv::Offloaded(ref o) => if o.is_disk() { Tier::Disk } else { Tier::Ram }, Kv::Resident(_) => Tier::Vram };
        let (directory, key) = &self.placement;
        let (host, device) = self.rows.slot_counts();
        Placement { key: key.clone(), weights, rows_streamed: self.rows.streamed(), kv, weight_slots: [host, device] }.write(directory)?;
        Ok(())
    }

    /// The end of the trial: the KV cache stays offloaded unless the pass with it on the GPU was faster by more than
    /// a percent (as little memory as there can be at the most speed).
    fn decide_kv(&mut self, whole: (Event, Event), offloaded_ms: f32) -> Result<()> {
        self.compute.synchronize()?;
        let resident_ms = whole.0.elapsed_ms(&whole.1)?;
        let keep_offloaded = offloaded_ms <= 1.01 * resident_ms && self.kv_device_bytes() <= crate::budget::available()?;
        if keep_offloaded {
            let Kv::Resident(caches) = std::mem::replace(&mut self.kv, Kv::Resident(Vec::new())) else { unreachable!() };
            self.kv = Kv::Offloaded(Offloaded::from_resident(caches, &self.compute)?);
        }
        println!("offloading calibrated: a pass {offloaded_ms:.0} ms with the KV cache in RAM, {resident_ms:.0} ms on the GPU; \
                  the cache {}", if keep_offloaded { "in RAM" } else { "on the GPU" });
        self.calibration = Calibration::Done;
        self.keep_placement()
    }

    /// The late copies of streamed rows since the last call (Rows::copy_waits).
    #[cfg(feature = "fps")]
    pub fn copy_waits(&self) -> Result<(usize, usize, f32)> {
        Ok(self.rows.copy_waits(&self.compute)?)
    }

    /// GPU bytes the calibration may still give the model: its streamed weight rows and an offloaded KV cache,
    /// while it has not placed them yet (none once it is done or off). T5 is resident only beyond this.
    pub fn gpu_claim_bytes(&self) -> usize {
        if !matches!(self.calibration, Calibration::Armed(_)) {
            return 0;
        }
        let rows = self.rows.streamed() * self.m.row_bytes;
        let kv = match &self.kv {
            Kv::Offloaded(o) => self.m.blocks * cache_format(&self.m).bytes(self.m.max_tokens + self.m.chunk_tokens,
                                                                            self.m.heads, self.m.head_dim) - o.slot_bytes(),
            Kv::Resident(_) => 0,
        };
        rows + kv
    }

    /// GPU bytes the KV caches take: all of them when resident, two slots when offloaded (bench).
    pub fn kv_device_bytes(&self) -> usize {
        let bytes = |c: &Buffers| c.k.bytes + c.ks.bytes + c.v.bytes + c.vs.bytes;
        match &self.kv {
            Kv::Resident(caches) => caches.iter().map(bytes).sum(),
            Kv::Offloaded(o) => o.slot_bytes(),
        }
    }

    /// Pinned RAM of the offloaded resources: weight rows and KV caches.
    pub fn disk_bytes(&self) -> (u64, u64) {
        match &self.kv { Kv::Offloaded(o) => o.disk_bytes(), _ => (0, 0) }
    }

    pub fn pinned_bytes(&self) -> usize {
        self.rows.pinned_bytes() + match &self.kv {
            Kv::Offloaded(o) => o.pinned_bytes(),
            Kv::Resident(_) => 0,
        }
    }

    fn scalar(&self, index: usize, value: f32) -> Result<Tensor> {
        self.compute.copy_to_device(self.scalars.at(index * SCALAR), &value.to_le_bytes())?;
        Ok(self.scalars.tensor(index * SCALAR, DType::F32, &[1]))
    }

    /// The prompt from its T5 embeddings [1, text_len, text_dim] float32 on the GPU, changed in the way of `cut`.
    pub fn set_prompt(&mut self, embeddings: &Tensor, cut: Cut) -> Result<()> {
        let s = self.compute.raw();
        // the text package is used only here: parked between prompts
        self.p.text.unpark(&self.compute)?;
        let text = self.p.text.run(&[*embeddings], s)?.remove(0);
        let mut cross = Vec::with_capacity(self.m.blocks);
        for b in 0..self.m.blocks {
            let row = self.rows.row::<false>(b, &self.compute)?;
            cross.push(self.p.cross.run(&[row, *text], s)?);
            self.rows.release(b, &self.compute)?;
        }
        self.cross = cross;
        drop(text);
        self.p.text.park(&self.compute)?;
        match cut {
            Cut::Same => {}
            Cut::Scene => {
                // LongLive 2.0's shot: positions move on, and the shot's first chunk is pinned in the ring
                self.rope_offset += self.m.shot_rope_offset;
                self.pin_next = true;
            }
            Cut::New => {
                self.ring.reset();
                self.start = 0;
                self.rope_offset = 0;
                self.pin_next = false;
            }
        }
        Ok(())
    }

    /// The height and width RoPE table of the block packages (rope::hw_table), [2, hw_rows, hw_pairs] float32; packages of
    /// before (hw_rows 0) hold it as a constant and take none. A new table is in effect from the next pass.
    pub fn set_hw_rope(&mut self, table: &[f32]) -> Result<()> {
        if self.m.hw_rows == 0 {
            return Ok(());
        }
        if table.len() != 2 * self.m.hw_rows * self.m.hw_pairs {
            return Err(format!("the RoPE table has {} numbers, the packages take 2 x {} x {}", table.len(), self.m.hw_rows, self.m.hw_pairs).into());
        }
        if self.hw_rope.is_none() {
            self.hw_rope = Some(DeviceBuffer::new(table.len() * 4)?);
        }
        let buffer = self.hw_rope.as_ref().unwrap();
        self.compute.copy_to_device(buffer.ptr, f32_bytes(table))?;
        self.compute.synchronize()?;
        Ok(())
    }

    /// The noise of `seed` from its beginning, as a run of its own would draw it.
    pub fn reseed(&mut self, seed: u64) {
        self.rng = rand::rngs::StdRng::seed_from_u64(seed);
    }

    fn hw_tensor(&self) -> Result<Option<Tensor>> {
        match (&self.hw_rope, self.m.hw_rows) {
            (_, 0) => Ok(None),
            (Some(b), rows) => Ok(Some(b.tensor(0, DType::F32, &[2, rows as i64, self.m.hw_pairs as i64]))),
            (None, _) => Err("the packages take the RoPE table as an input: set_hw_rope first".into()),
        }
    }

    /// One pass of the model over the chunk `x` at timestep `t`: the tokens after the last block and the time
    /// embedding.
    /// `step` and `at`: the block package and where the chunk is written (the ring before this chunk's commit);
    /// `write`: the pass that writes the clean chunk, with the commit's copies (an offloaded cache does them here).
    fn pass<const TIMED: bool>(&mut self, x: Tensor, t: f32, step: usize, at: usize, write: Option<&Write>) -> Result<(Output, Output)> {
        let s = self.compute.raw();
        let t = self.scalar(0, t)?;
        let mut pre = self.p.pre.run(&[x, t], s)?.into_iter();
        let (mut tokens, e0, t_emb) = (pre.next().unwrap(), pre.next().unwrap(), pre.next().unwrap());
        let package = &self.p.blocks[step];
        if let Kv::Offloaded(o) = &mut self.kv {
            o.begin_pass(at)?;
        }
        let time = self.time_rows.tensor(0, DType::F32, &[2, self.m.chunk as i64, self.m.time_pairs as i64]);
        let hw = self.hw_tensor()?;
        // cache_write clean_pass_sink: the pass that writes the chunk reads the sink and the chunk only
        let mask = match (write, self.cache_write) {
            (Some(_), crate::config::CacheWrite::CleanPassSink) => self.key_blocks_write.as_ref(),
            _ => self.key_blocks.as_ref(),
        };
        let frames = mask.map(|b| b.tensor(0, DType::I32, &[key_blocks(&self.m) as i64]));
        // the calibration times the blocks of the first pass that reads a full cache
        let full = step + 1 == self.m.block_steps;
        self.rows.profile_cpu(TIMED || matches!(self.calibration, Calibration::Armed(..)));
        let mut times = match self.calibration {
            Calibration::Armed(..) if full => Some(Vec::with_capacity(self.m.blocks)),
            _ => None,
        };
        let whole = match self.calibration {
            Calibration::Armed(..) | Calibration::Trial(_) if full => {
                let (start, end) = (Event::timed()?, Event::timed()?);
                start.record(&self.compute)?;
                Some((start, end))
            }
            _ => None,
        };
        let descent = self.descent.take();
        // the metrics are of the first chunk of a video (its attention sees its own keys only), of the sampler's passes
        let measuring = write.is_none() && self.start == 0
            && descent.as_ref().is_some_and(|d| d.probe.is_some() && d.report.latent.is_empty());
        let pass_index = descent.as_ref().map_or(0, |d| d.report.records.iter().map(|r| r.pass + 1).max().unwrap_or(0));
        let mut records = Vec::new();
        for b in 0..self.m.blocks {
            let row = self.rows.row::<TIMED>(b, &self.compute)?;
            if let Some((patch, offset, bytes)) = descent.as_ref().and_then(|d| d.patch.as_ref()) {
                self.compute.copy_on_device(row.data as u64 + *offset as u64, patch.at(b * bytes), *bytes)?;
            }
            let heads = match (&descent, measuring) {
                (Some(Descent { probe: Some((probe, queries)), .. }), true) =>
                    self.measure_attention(probe, queries, row, *tokens, *e0, time, hw)?,
                _ => Vec::new(),
            };
            let [k, ks, v, vs] = match &self.kv {
                Kv::Resident(caches) => caches[b].tensors(),
                Kv::Offloaded(o) => o.tensors(b, &self.compute)?,
            };
            let cross = &self.cross[b];
            let span = match times {
                Some(_) => {
                    let (start, end) = (Event::timed()?, Event::timed()?);
                    start.record(&self.compute)?; // after the wait for the row: the block's own time
                    Some((start, end))
                }
                None => None,
            };
            let mut inputs = vec![row, *tokens, *e0, *cross[0], *cross[1], time];
            inputs.extend(hw);
            inputs.extend([k, ks, v, vs]);
            inputs.extend(frames);
            let mut out = package.run(&inputs, s)?;
            if let (Some(times), Some((start, end))) = (&mut times, span) {
                end.record(&self.compute)?;
                times.push((start, end));
            }
            self.rows.release(b, &self.compute)?;
            if let Kv::Offloaded(o) = &mut self.kv {
                o.end_block(b, &self.compute, write)?;
            }
            tokens = out.remove(0);
            if measuring {
                let values = self.host_bf16(&tokens)?;
                records.push(crate::descent::Record { pass: pass_index, block: b, heads,
                                                      rms: crate::descent::token_rms(&values, values.len() / self.m.chunk_tokens) });
            }
        }
        self.descent = descent;
        if let Some(d) = self.descent.as_mut() { d.report.records.extend(records); }
        if let Some((start, end)) = whole {
            end.record(&self.compute)?;
            self.calibration = match (times, &self.calibration) {
                (Some(times), Calibration::Armed(c)) => Calibration::Measuring(times, (start, end), *c),
                (_, Calibration::Trial(a)) => Calibration::TrialMeasuring((start, end), *a),
                _ => unreachable!(),
            };
        }
        Ok((tokens, t_emb))
    }

    /// The latents [C, chunk, H, W] float32 of the next chunk, from `noise` of that shape or fresh noise.
    #[cfg(any(test, feature = "debug-tools"))]
    pub fn next_chunk(&mut self, noise: Option<&[f32]>) -> Result<Output> {
        self.next_chunk_timed::<false>(noise)
    }
    /// Whether the chunk computed last attended to the full KV window.
    pub fn window_full(&self) -> bool { full_window(self.start, self.m.chunk, self.m.tokens_per_frame, self.m.max_tokens) }
    pub fn next_chunk_timed<const TIMED: bool>(&mut self, noise: Option<&[f32]>) -> Result<Output> {
        let (_, total) = cudarc::driver::result::mem_get_info()?;
        if let Some(t5) = &self.m.t5 {
            self.reserve = self.offloading.margin_bytes(total as usize) + self.offloading.activation_bytes(t5.activation_bytes)?
                + self.t5_slot_depth.load(std::sync::atomic::Ordering::Relaxed) * t5.row_bytes;
        }
        let now = std::time::Instant::now();
        if let Some(previous) = self.last_chunk_started.replace(now) { self.observed_chunk_s = Some((now - previous).as_secs_f64()); }
        if crate::budget::available()? == 0 && self.offloading.enabled {
            self.compute.synchronize()?;
            if self.offloading.tier(Resource::BlockWeights) == Tier::Auto { self.rows.to_disk(&self.compute)?; }
            // the KV cache is not moved to the disk under "auto": it is written every chunk
            // No automatic readmission this run: avoid RAM/SSD oscillation under desktop load.
            self.calibration = Calibration::Done;
        }
        match std::mem::replace(&mut self.calibration, Calibration::Done) {
            Calibration::Measuring(times, whole, c) => self.calibrate(times, whole, c)?,
            Calibration::TrialMeasuring(whole, None) => {
                // the offloaded pass is measured: the next one with the cache on the GPU
                self.compute.synchronize()?;
                let offloaded = whole.0.elapsed_ms(&whole.1)?;
                let (free, _) = cudarc::driver::result::mem_get_info()?;
                let bytes = self.m.blocks * cache_format(&self.m).bytes(self.m.max_tokens + self.m.chunk_tokens, self.m.heads, self.m.head_dim);
                if !crate::budget::fits(free, bytes, self.reserve + self.m.generation_workspace_bytes) {
                    self.calibration = Calibration::Done;
                    self.keep_placement()?;
                    return self.next_chunk_timed::<TIMED>(noise);
                }
                let Kv::Offloaded(o) = std::mem::replace(&mut self.kv, Kv::Resident(Vec::new())) else { unreachable!() };
                self.kv = Kv::Resident(o.into_resident(&self.compute)?);
                self.calibration = Calibration::Trial(Some(offloaded));
            }
            Calibration::TrialMeasuring(whole, Some(offloaded)) => self.decide_kv(whole, offloaded)?,
            other => self.calibration = other,
        }
        let m = &self.m;
        let s0 = self.start + self.rope_offset;
        let (pairs, chunk) = (m.time_pairs, m.chunk);
        assert!(s0 + chunk <= m.positions, "the video is longer than the RoPE table");
        let mut rows = Vec::with_capacity(2 * chunk * pairs);
        for half in 0..2 {
            let from = (half * m.positions + s0) * pairs;
            rows.extend_from_slice(&self.time_rope[from..from + chunk * pairs]);
        }
        self.compute.copy_to_device(self.time_rows.ptr, f32_bytes(&rows))?;
        if let (Some(buffer), Some((_, frames))) = (&self.key_blocks, m.kernels.block_sparsity()) {
            // the ring before this chunk's commit: every pass of the chunk, the writing one too, reads these keys
            let mask = self.ring.allowed_key_blocks(frames.sink, frames.recent_frames, 64);
            let bytes: Vec<u8> = mask.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.compute.copy_to_device(buffer.ptr, &bytes)?;
        }
        if let (Some(buffer), crate::config::CacheWrite::CleanPassSink) = (&self.key_blocks_write, self.cache_write) {
            let mask = self.ring.allowed_key_blocks(true, 0, 64);
            let bytes: Vec<u8> = mask.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.compute.copy_to_device(buffer.ptr, &bytes)?;
        }
        let count = m.latent.iter().product::<usize>();
        let fresh: Vec<f32>;
        let noise = match noise {
            Some(n) => n,
            None => {
                let normal = rand_distr::StandardNormal;
                fresh = match self.descent.as_ref().and_then(|d| d.native_noise) {
                    Some((hn, wn, spectral)) => {
                        let [c, f, h, w] = m.latent;
                        let native: Vec<f32> = (0..c * f * hn * wn).map(|_| normal.sample(&mut self.rng)).collect();
                        if spectral { crate::descent::spectral_noise(&native, c * f, hn, wn, h, w) }
                        else { crate::descent::resize_noise(&native, c * f, hn, wn, h, w) }
                    }
                    None => (0..count).map(|_| normal.sample(&mut self.rng)).collect(),
                };
                &fresh
            }
        };
        assert_eq!(noise.len(), count);
        self.compute.copy_to_device(self.noise.ptr, f32_bytes(noise))?;
        let shape: Vec<i64> = self.m.latent.iter().map(|&v| v as i64).collect();
        let mut x = self.noise.tensor(0, DType::F32, &shape);
        let mut kept: Option<Output> = None;
        let (step, at) = (self.ring.step(), self.ring.saved);
        let plan = chunk_passes(self.m.timesteps.len(), self.cache_write);
        // the chunk kept (the commit): its copies run after the pass that writes the chunk's keys and values
        let copies = self.ring.commit();
        let write = Write { at, n: self.m.chunk_tokens, copies: &copies };
        for pass in &plan {
            let PassKind::Sample { step: k, write: writes } = *pass else { continue };
            let (tokens, t_emb) = self.pass::<TIMED>(x, self.m.timesteps[k], step, at, writes.then_some(&write))?;
            let c = self.scalar(1, self.m.sampler[k])?;
            let next = self.p.post.run(&[*tokens, *t_emb, x, c], self.compute.raw())?.remove(0);
            x = *next;
            kept = Some(next);
        }
        if self.start == 0 && self.descent.as_ref().is_some_and(|d| d.probe.is_some() && d.report.latent.is_empty()) {
            let latent = kept.as_ref().unwrap();
            let mut bytes = vec![0u8; latent.bytes()];
            self.compute.synchronize()?;
            self.compute.copy_to_host(&mut bytes, latent.data as u64)?;
            self.compute.synchronize()?;
            let d = self.descent.as_mut().unwrap();
            d.report.latent = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            d.report.latent_shape = self.m.latent;
        }
        // cache_write clean_pass: the clean chunk written into the caches at t = 0, as trained (write_pass); the pass's
        // output is not needed
        let last_step = if plan.contains(&PassKind::Clean) { self.read_chunk_kv(at)? } else { None };
        // generate.kv_probe: passes over the clean chunk noised to t, each leaving its keys and values at `at`; the pass
        // at t = 0 then writes the chunk's own over them
        let mut probes = Vec::new();
        if last_step.is_some() && !self.kv_probe.is_empty() {
            let latent = kept.as_ref().unwrap();
            let mut bytes = vec![0u8; latent.bytes()];
            self.compute.synchronize()?;
            self.compute.copy_to_host(&mut bytes, latent.data as u64)?;
            self.compute.synchronize()?;
            let x0: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let shape: Vec<i64> = self.m.latent.iter().map(|&v| v as i64).collect();
            for t in self.kv_probe.clone() {
                let noise: Vec<f32> = (0..x0.len()).map(|_| rand_distr::StandardNormal.sample(&mut self.probe_rng)).collect();
                let buffer = self.probe_x.as_ref().unwrap();
                self.compute.copy_to_device(buffer.ptr, f32_bytes(&crate::kvwrite::noised(&x0, &noise, t)))?;
                let xt = buffer.tensor(0, DType::F32, &shape);
                drop(self.pass::<TIMED>(xt, t as f32, step, at, None)?);
                probes.push((t, self.read_chunk_kv(at)?.unwrap()));
            }
        }
        if plan.contains(&PassKind::Clean) {
            drop(self.pass::<TIMED>(x, 0.0, step, at, Some(&write))?);
        }
        if let (Some(before), Some(after)) = (last_step, self.read_chunk_kv(at)?) {
            let (h, d) = (self.m.heads, self.m.head_dim);
            let report = self.kv_write.as_mut().unwrap();
            let compare = |sums: &mut Vec<crate::kvwrite::Sums>, before: &[(Vec<u8>, Vec<f32>, Vec<u8>, Vec<f32>)]| {
                for (b, ((sk, sks, sv, svs), (ck, cks, cv, cvs))) in before.iter().zip(&after).enumerate() {
                    for t in 0..sks.len() / h {
                        let (rows, scales) = (t * h * d..(t + 1) * h * d, t * h..(t + 1) * h);
                        sums[b].add_token(&crate::kvwrite::dequantize(&sk[rows.clone()], &sks[scales.clone()], d),
                                          &crate::kvwrite::dequantize(&ck[rows.clone()], &cks[scales.clone()], d),
                                          &crate::kvwrite::dequantize(&sv[rows.clone()], &svs[scales.clone()], d),
                                          &crate::kvwrite::dequantize(&cv[rows], &cvs[scales], d));
                    }
                }
            };
            compare(&mut report.blocks, &before);
            for (t, snapshot) in &probes {
                compare(report.probe(*t).unwrap(), snapshot);
            }
            report.chunks += 1;
        }
        if let Kv::Resident(caches) = &self.kv {
            for cache in caches {
                cache.copy(&copies, &self.compute)?;
            }
        }
        if self.pin_next {
            self.ring.pin_last();
            self.pin_next = false;
        }
        self.start += self.m.chunk;
        Ok(kept.unwrap())
    }

    /// The decoder from the start of a video again: no memory, the first frames trimmed.
    pub fn reset_decoder(&mut self) {
        self.memory.clear();
        self.trim = self.m.decoder_trim;
    }

    /// The frames of a chunk's latents as uint8 pixels [H, W, 3] each (TAEHVStream, one latent frame at a time).
    #[cfg(feature = "debug-tools")]
    pub fn decode(&mut self, latents: &Tensor) -> Result<Vec<Vec<u8>>> {
        self.start_decode(latents)?;
        self.finish_decode()
    }

    /// Queues the decoding of a chunk and the copies of its pixels to the host; nothing waits for them. The next
    /// chunk can be queued behind it before finish_decode, so that the GPU does not wait for the host in between.
    pub fn start_decode(&mut self, latents: &Tensor) -> Result<()> {
        assert!(self.pending.is_empty(), "a chunk is still being decoded");
        let [channels, chunk, h, w] = self.m.latent;
        let plane = h * w * 4;
        let frame_bytes = self.m.height * self.m.width * 3;
        let mut offset = 0;
        for f in 0..chunk {
            // latents[:, f] contiguous: one row of h w floats per channel
            self.compute.copy_rows(self.latent.ptr, plane, latents.data as u64 + (f * plane) as u64, chunk * plane,
                                   plane, channels)?;
            let latent = self.latent.tensor(0, DType::F32, &[channels as i64, 1, h as i64, w as i64]);
            let mut inputs = vec![latent];
            if self.memory.is_empty() {
                for (buffer, shape) in self.zeros.iter().zip(&self.m.decoder_memory) {
                    inputs.push(buffer.tensor(0, DType::F16, shape));
                }
            } else {
                inputs.extend(self.memory.iter().map(|o| **o));
            }
            let mut out = self.p.decoder.run(&inputs, self.compute.raw())?;
            let pixels = out.remove(0);
            self.memory = out;
            let count = pixels.shape()[0] as usize;
            let bytes = count * frame_bytes;
            let host = &mut self.pixels.as_mut_slice()[offset..offset + bytes];
            self.compute.copy_to_host(host, pixels.data as u64)?;
            self.pending.push((offset, count));
            offset += bytes;
        }
        self.decoded.record(&self.compute)?;
        Ok(())
    }

    /// The frames of the chunk start_decode queued, once its copies are done.
    pub fn finish_decode(&mut self) -> Result<Vec<Vec<u8>>> {
        self.decoded.synchronize()?;
        let frame_bytes = self.m.height * self.m.width * 3;
        let mut frames = Vec::with_capacity(4 * self.m.chunk);
        for (offset, count) in std::mem::take(&mut self.pending) {
            for i in self.trim.min(count)..count {
                let at = offset + i * frame_bytes;
                frames.push(self.pixels.as_slice()[at..at + frame_bytes].to_vec());
            }
            self.trim = 0;
        }
        Ok(frames)
    }
}

/// Whether the chunk that ends at latent frame `start_after` attended to the full KV window: the cache before it
/// held `max_tokens` tokens.
pub fn full_window(start_after: usize, chunk: usize, tokens_per_frame: usize, max_tokens: usize) -> bool {
    start_after >= chunk && (start_after - chunk) * tokens_per_frame >= max_tokens
}

#[cfg(test)]
mod pass_plan_tests {
    use super::*;
    use crate::config::CacheWrite;

    /// clean_pass: the sampler's steps write nothing that is kept, a pass at t = 0 writes the chunk; last_step: the
    /// sampler's last pass writes it and there is no third pass
    #[test]
    fn a_chunk_is_two_sampler_passes_and_where_the_cache_is_written() {
        assert_eq!(chunk_passes(2, CacheWrite::CleanPass),
                   vec![PassKind::Sample { step: 0, write: false }, PassKind::Sample { step: 1, write: false }, PassKind::Clean]);
        assert_eq!(chunk_passes(2, CacheWrite::CleanPassSink), chunk_passes(2, CacheWrite::CleanPass));
        assert_eq!(chunk_passes(2, CacheWrite::LastStep),
                   vec![PassKind::Sample { step: 0, write: false }, PassKind::Sample { step: 1, write: true }]);
    }

    /// 544x960, window 32: chunk 8 latent frames of 510 tokens, cache 12240 tokens. The chunk just computed had the
    /// full window when the cache before it held 24 frames: chunks 0, 1, 2 fill it, chunk 3 is the first full one.
    #[test]
    fn a_chunk_has_the_full_window_once_the_cache_before_it_is_full() {
        let full: Vec<bool> = (1..=6).map(|k| full_window(8 * k, 8, 510, 12240)).collect();
        assert_eq!(full, vec![false, false, false, true, true, true]);
        assert!(!full_window(0, 8, 510, 12240));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ATOMIC_LIVE_PACK: &str = "artifacts/live/512x928-sage-cross";

    /// The video of the packages of 512x928, the operators and LibTorch loaded once per test.
    fn video(offloading: &Offloading) -> Video {
        let operators: Vec<std::path::PathBuf> = ["live_w4a4", "live_sage"].iter()
            .map(|n| crate::root().join("ops").join("build").join(format!("{n}.dll"))).collect();
        let runtime = aoti::Runtime::load(&aoti::Runtime::default_torch_lib(), &operators).unwrap();
        // the primary context lives as long as the test process (a Gpu dropped would release it)
        static GPU: std::sync::OnceLock<crate::gpu::Gpu> = std::sync::OnceLock::new();
        GPU.get_or_init(|| crate::gpu::Gpu::new().unwrap()).bind().unwrap();
        let directory = crate::root().join(ATOMIC_LIVE_PACK);
        let m = Manifest::read(&directory).unwrap();
        let mut v = Video::load(&directory, m, runtime, 0, offloading).unwrap();
        // a prompt of zeros: what is compared is the cache, not the text
        let text = DeviceBuffer::zeroed(v.m.text_len * v.m.text_dim * 4, &v.compute).unwrap();
        let tensor = text.tensor(0, DType::F32, &[1, v.m.text_len as i64, v.m.text_dim as i64]);
        v.set_prompt(&tensor, Cut::Same).unwrap();
        v
    }

    /// The clean latents of `chunks` chunks on noise of seed 7.
    fn latents(v: &mut Video, chunks: usize) -> Vec<Vec<f32>> {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let count = v.m.latent.iter().product::<usize>();
        (0..chunks).map(|_| {
            let noise: Vec<f32> = (0..count).map(|_| rand_distr::StandardNormal.sample(&mut rng)).collect();
            let x0 = v.next_chunk(Some(&noise)).unwrap();
            let mut host = vec![0f32; count];
            let bytes = unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr() as *mut u8, count * 4) };
            v.compute.copy_to_host(bytes, x0.data as u64).unwrap();
            v.compute.synchronize().unwrap();
            host
        }).collect()
    }

    fn relative(a: &[f32], b: &[f32]) -> f64 {
        let d: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
        let n: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
        (d / n).sqrt()
    }

    fn tiers(weights: Tier, kv: Tier) -> Offloading {
        let mut o = Offloading::default();
        o.resources.insert(Resource::BlockWeights, weights);
        o.resources.insert(Resource::KvCache, kv);
        o
    }

    /// The text package is used only when a prompt is set: between prompts its weights are off the GPU, and with
    /// them back from the disk it gives the text embedding it gave, bit for bit (the cross-attention keys after it
    /// differ in about one byte in a million between any two runs: the W4A4 GEMM is not deterministic).
    /// Needs the GPU and the atomic 512x928 Live pack: cargo test -- --ignored
    #[test]
    #[ignore]
    fn the_text_package_is_off_the_gpu_between_prompts() {
        let mut v = video(&Offloading::default());
        assert_eq!(v.p.text.device_bytes(), 0, "the text package's weights stay on the GPU after the prompt");
        let embeddings = DeviceBuffer::zeroed(v.m.text_len * v.m.text_dim * 4, &v.compute).unwrap();
        let tensor = embeddings.tensor(0, DType::F32, &[1, v.m.text_len as i64, v.m.text_dim as i64]);
        let mut text = || {
            v.p.text.unpark(&v.compute).unwrap();
            let t = v.p.text.run(&[tensor], v.compute.raw()).unwrap().remove(0);
            let mut host = vec![0u8; t.bytes()];
            v.compute.copy_to_host(&mut host, t.data as u64).unwrap();
            v.p.text.park(&v.compute).unwrap();
            host
        };
        let (first, again) = (text(), text());
        assert!(!first.is_empty() && first == again, "the text embedding differs once the weights came back");
        v.set_prompt(&tensor, Cut::Same).unwrap();
        assert_eq!(v.p.text.device_bytes(), 0);
    }

    /// The KV cache in RAM gives chunks as close to those of the cache on the GPU as two runs of the cache on the GPU
    /// are to each other (the pipeline is not deterministic: Sage sums with atomics, and INT4 rounding amplifies the
    /// last bits, so two identical runs part by about half of the latents' norm), through the fill of the ring and
    /// its first evictions (6 chunks); and of the cache only two slots stay on the GPU. Needs the GPU and
    /// the atomic 512x928 Live pack: cargo test -- --ignored
    #[test]
    #[ignore]
    fn the_kv_cache_in_ram_gives_the_chunks_of_the_cache_on_the_gpu() {
        let chunks = 6;
        let (resident, resident_bytes) = {
            let mut v = video(&tiers(Tier::Ram, Tier::Vram));
            (latents(&mut v, chunks), v.kv_device_bytes())
        };
        let again = latents(&mut video(&tiers(Tier::Ram, Tier::Vram)), chunks);
        let (offloaded, offloaded_bytes) = {
            let mut v = video(&tiers(Tier::Ram, Tier::Ram));
            (latents(&mut v, chunks), v.kv_device_bytes())
        };
        let (mut errors, mut noises) = (0.0, 0.0);
        for c in 0..chunks {
            let noise = relative(&again[c], &resident[c]);
            let error = relative(&offloaded[c], &resident[c]);
            println!("chunk {c}: offloaded {error:.2e}, two resident runs {noise:.2e}");
            errors += error;
            noises += noise;
        }
        assert!(errors <= 1.5 * noises, "offloaded {errors:.3} against two resident runs {noises:.3}");
        let m = Manifest::read(&crate::root().join(ATOMIC_LIVE_PACK)).unwrap();
        let one = cache_format(&m).bytes(m.max_tokens + m.chunk_tokens, m.heads, m.head_dim);
        println!("KV cache on the GPU: {resident_bytes} resident, {offloaded_bytes} offloaded");
        assert_eq!(resident_bytes, m.blocks * one);
        assert_eq!(offloaded_bytes, 2 * one);
    }

    /// The transport of an offloaded cache alone, deterministic: over chunks that fill the ring, evict, pin a shot
    /// and start a new video, every block's cache in RAM after the pass that writes equals a resident cache that took
    /// the same chunks, byte for byte (the chunks written as known bytes in place of a block package). Needs the GPU.
    #[test]
    #[ignore]
    fn an_offloaded_cache_keeps_what_a_resident_one_keeps() {
        check_cache_transport(Format::Fp8);
        check_cache_transport(Format::Bf16);
    }

    fn check_cache_transport(format: Format) {
        static GPU: std::sync::OnceLock<crate::gpu::Gpu> = std::sync::OnceLock::new();
        GPU.get_or_init(|| crate::gpu::Gpu::new().unwrap()).bind().unwrap();
        let (blocks, per, chunk, heads, head_dim) = (3, 5, 8, 2, 16);
        let (max_tokens, sink) = (24 * per, 8 * per);
        let n = chunk * per;
        let compute = Stream::new().unwrap();
        let new = || Buffers::new(max_tokens + n, heads, head_dim, format, &compute).unwrap();
        let resident: Vec<Buffers> = (0..blocks).map(|_| new()).collect();
        let mut offloaded = Offloaded::from_resident((0..blocks).map(|_| new()).collect(), &compute).unwrap();
        let mut ring = Ring::new(max_tokens, sink, chunk, per);
        let token = format.token_bytes(heads, head_dim);
        // what a block package writes at `at`: bytes from the pass, block and buffer numbers
        let bytes = |pass: usize, b: usize, i: usize| -> Vec<u8> {
            (0..n * token[i]).map(|j| (pass * 31 + b * 7 + i * 3 + j) as u8).collect()
        };
        let write = |ptrs: [u64; 4], at: usize, pass: usize, b: usize| {
            for i in 0..4 {
                compute.copy_to_device(ptrs[i] + (at * token[i]) as u64, &bytes(pass, b, i)).unwrap();
            }
        };
        let script = ["c", "c", "c", "c", "c", "shot", "c", "c", "c", "new", "c", "c", "c", "c"];
        let (mut c, mut pin) = (0, false);
        for op in script {
            match op {
                "shot" => pin = true,
                "new" => ring.reset(),
                _ => {
                    let at = ring.saved;
                    let copies = ring.clone().commit();
                    for pass in 0..3 {
                        let last = pass == 2;
                        let w = Write { at, n, copies: &copies };
                        offloaded.begin_pass(at).unwrap();
                        for b in 0..blocks {
                            let t = offloaded.tensors(b, &compute).unwrap();
                            write([0, 1, 2, 3].map(|i| t[i].data as u64), at, c * 3 + pass, b);
                            offloaded.end_block(b, &compute, last.then_some(&w)).unwrap();
                            let r = &resident[b];
                            write([r.k.ptr, r.ks.ptr, r.v.ptr, r.vs.ptr], at, c * 3 + pass, b);
                        }
                    }
                    assert_eq!(ring.commit(), copies);
                    for r in &resident {
                        r.copy(&copies, &compute).unwrap();
                    }
                    if pin {
                        ring.pin_last();
                        pin = false;
                    }
                    c += 1;
                    // the kept part of every cache, [0, saved): in RAM and on the GPU alike
                    compute.synchronize().unwrap();
                    let back = offloaded.clone_host().unwrap();
                    for b in 0..blocks {
                        let r = &resident[b];
                        for (i, device) in [&r.k, &r.ks, &r.v, &r.vs].into_iter().enumerate() {
                            let len = ring.saved * token[i];
                            let mut want = vec![0u8; len];
                            compute.copy_to_host(&mut want, device.ptr).unwrap();
                            compute.synchronize().unwrap();
                            assert!(back[b][i][..len] == want[..], "chunk {c}, block {b}, buffer {i}");
                        }
                    }
                }
            }
        }
    }
}
