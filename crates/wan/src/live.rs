//! The live generation: the generator of the window's video, in a thread of its own. It makes the chunks, hands
//! their frames to the window (window.rs) and tells it what it shows through `Status`. Offline (offline.rs) is its
//! pair: the same generator, its frames into mp4 files instead.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use eframe::egui;
use live_protocol::Cut;

use crate::prompts::{Inbox, Prompt};
use crate::video::{Result, Video};
use crate::Args;

/// What the generating thread tells the window.
#[derive(Default)]
pub struct Status {
    pub prompt: String,
    /// seconds of the last chunk, generated and decoded
    pub chunk_s: Option<f64>,
    pub frames_per_chunk: usize,
    pub error: Option<String>,
    pub closed: bool,
}

/// The output of live: the frames to the window, and what it shows (the prompt, the seconds of the chunk).
struct Window {
    frames: std::sync::mpsc::SyncSender<Vec<u8>>,
    status: Arc<Mutex<Status>>,
    repaint: egui::Context,
    started: Instant,
}

impl crate::generation::Output for Window {
    fn put(&mut self, chunk: Vec<Vec<u8>>, _: &Video, prompt: &str) -> Result<()> {
        if chunk.is_empty() { return Ok(()); }
        let seconds = self.started.elapsed().as_secs_f64();
        self.started = Instant::now();
        {
            let mut state = self.status.lock().unwrap();
            state.prompt = prompt.into(); state.chunk_s = Some(seconds);
            state.frames_per_chunk = chunk.len();
        }
        send(&self.frames, chunk)?;
        self.repaint.request_repaint();
        Ok(())
    }
}

/// Both scripted playback and interactive prompts use the common generator.
pub fn generate<M: crate::telemetry::Probe>(args: Args, inbox: Inbox, frames: std::sync::mpsc::SyncSender<Vec<u8>>,
            status: Arc<Mutex<Status>>, repaint: egui::Context, script: Vec<crate::generation::Sequence>,
            metrics: M) -> Result<()> {
    let mut generator = crate::generation::Generator::start(&args, metrics)?;
    crate::stage::enter(crate::stage::Step::FirstChunk);
    let mut emit = Window { frames, status: status.clone(), repaint, started: Instant::now() };
    if !script.is_empty() {
        for (_, steps) in script { generator.script(&steps, &mut emit)?; }
        return generator.finish_metrics();
    }
    let Some(first) = first_prompt(&args, &inbox, &status) else { return generator.finish_metrics() };
    match generator.interactive(first, &inbox, None, &mut emit) {
        Ok(_) => generator.finish_metrics(),
        Err(e) if e.is::<std::sync::mpsc::SendError<Vec<u8>>>() => generator.finish_metrics(),
        Err(e) => Err(e),
    }
}

/// Use the configured prompt, or wait for one while the window stays open.
fn first_prompt(args: &Args, inbox: &Inbox, status: &Mutex<Status>) -> Option<Prompt> {
    if args.pipeline.generate.prompts.initial().is_none() { crate::stage::detail("waiting for a prompt"); }
    inbox.first(args.pipeline.generate.prompts.initial(), Cut::Same, || status.lock().unwrap().closed)
}

fn send(frames: &std::sync::mpsc::SyncSender<Vec<u8>>, chunk: Vec<Vec<u8>>) -> Result<()> {
    for frame in chunk {
        frames.send(frame)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::sync_channel;
    use std::time::Duration;

    /// A prompt changed while the video runs: T5 reads and computes beside the video, which goes on with the prompt it
    /// has, so that no chunk after the change takes more than a third longer than the chunks before it.
    /// Needs the GPU and artifacts/live/512x928: cargo test -- --ignored --nocapture
    #[test]
    #[ignore]
    fn the_video_goes_on_while_a_prompt_is_encoded() {
        let mut args = crate::defaults(&crate::root().join("configs").join("mvp1.json"));
        args.pipeline.export.output = "artifacts/live/512x928".into();
        let inbox = Inbox::default();
        let (tx, rx) = sync_channel(1 << 16); // the test takes every frame at once: nothing waits for it
        let status = Arc::new(Mutex::new(Status::default()));
        let generating = {
            let inbox = inbox.clone();
            std::thread::spawn(move || generate(args, inbox, tx, status, egui::Context::default(), Vec::new(), crate::telemetry::Off))
        };
        // a chunk's frames come together; a chunk begins where a frame comes 0.3 s or more after the one before
        let mut chunks: Vec<Instant> = Vec::new();
        let mut last = Instant::now();
        let (before, after) = (8, 6);
        let mut changed = None;
        while chunks.len() < before + after {
            rx.recv().expect("the video stopped");
            let now = Instant::now();
            if chunks.is_empty() || now - last > Duration::from_millis(300) {
                chunks.push(now);
                if chunks.len() == before {
                    inbox.put(&live_protocol::line(Cut::Same, "A red fox walks through a snowy forest at dusk"));
                    changed = Some(chunks.len());
                }
            }
            last = now;
        }
        drop(rx);
        let _ = generating.join();
        let gaps: Vec<f64> = chunks.windows(2).map(|w| (w[1] - w[0]).as_secs_f64()).collect();
        let changed = changed.unwrap() - 1; // the gap from the chunk the prompt came in on
        let mut steady = gaps[3..changed].to_vec(); // the cache full and calibrated from the fourth chunk on
        steady.sort_by(f64::total_cmp);
        let typical = steady[steady.len() / 2];
        let worst = gaps[changed..].iter().cloned().fold(0.0, f64::max);
        println!("chunks every {typical:.2} s before the prompt, at most {worst:.2} s after it: {gaps:.2?}");
        assert!(worst < 1.33 * typical, "the video stood {:.2} s for the prompt", worst - typical);
    }
}
