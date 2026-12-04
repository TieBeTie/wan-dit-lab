//! Native runtime: loads validated packages after preparation has finished.
#[cfg(feature = "debug-tools")]
use std::time::Instant;
use live_protocol::Cut;
use crate::Args;
use crate::gpu::DeviceBuffer;
use crate::prompts::Prompt;
use crate::t5::T5;
use crate::video::{Result, Video};
use crate::manifest;

/// LibTorch, the operators live::* and the GPU, then the video and T5 over the packages.
pub fn load(args: &Args) -> Result<(Video, T5, DeviceBuffer)> {
    crate::budget::configure(args.pipeline.generate.offloading.ram_margin_fraction);
    let manifest = manifest::Manifest::read_for(&args.packages(), &args.pipeline.export.kernels)?;
    let (runtime, gpu) = crate::gpu::load()?;
    #[cfg(feature = "debug-tools")]
    let used = |what: &str| {
        let (free, total) = gpu.memory().unwrap_or((0, 0));
        let (allocated, _, _) = runtime.memory_peak(crate::gpu::DEVICE);
        println!("GPU used after {what}: {:.0} MiB (torch allocated {:.0} MiB)", (total - free) as f64 / 1048576.0,
                 allocated as f64 / 1048576.0);
    };
    #[cfg(feature = "debug-tools")]
    used("the context and the operators");
    let video = load_video(args, manifest, &runtime)?;
    #[cfg(feature = "debug-tools")]
    used("the video's packages and buffers");
    let (t5, embeddings) = crate::t5::load_for(args, &video, &runtime, &gpu)?;
    #[cfg(feature = "debug-tools")]
    used("T5");
    Ok((video, t5, embeddings))
}

fn load_video(args: &Args, manifest: manifest::Manifest, runtime: &aoti::Runtime) -> Result<Video> {
    crate::stage::enter(crate::stage::Step::Video);
    let mut video = Video::load(&args.packages(), manifest, runtime.clone(), args.pipeline.generate.seed, &args.pipeline.generate.offloading)?;
    crate::rope::apply(&mut video, &args.pipeline.export.rope)?;
    let g = &args.pipeline.generate;
    video.set_descent(&args.packages(), g.descent.as_ref(), &g.sampling, args.pipeline.export.sampling.timestep_shift,
                      g.debug.includes(crate::config::DebugTool::Descent), g.seed)?;
    video.set_kv_cache_write(g.cache_write, &g.debug, g.kv_probe.as_deref().unwrap_or(&[]))?;
    Ok(video)
}

/// The prompt as the model takes it: a shot's prompt begins as LongLive 2.0 marks a cut.
pub fn model_prompt(video: &Video, p: &Prompt) -> String {
    if p.cut == Cut::Scene { format!("{}{}", video.m.scene_prefix, p.text) } else { p.text.clone() }
}

#[cfg(feature = "debug-tools")]
pub fn set_prompt(video: &mut Video, t5: &mut T5, embeddings: &DeviceBuffer, p: &Prompt) -> Result<f64> {
    let start = Instant::now();
    t5.encode(&model_prompt(video, p), embeddings, &video.compute)?;
    #[cfg(feature = "debug-tools")]
    let encoded = start.elapsed().as_secs_f64();
    let tensor = t5.tensor(embeddings);
    video.set_prompt(&tensor, p.cut)?;
    #[cfg(feature = "debug-tools")]
    {
        video.compute.synchronize()?;
        let all = start.elapsed().as_secs_f64();
        println!("a prompt: T5 {:.0} ms, text embedding and cross-attention keys of 30 blocks {:.0} ms",
                 encoded * 1e3, (all - encoded) * 1e3);
    }
    Ok(start.elapsed().as_secs_f64())
}
