//! The offline mode (configs/offline.json, "mode": "offline"): chains of prompts of configs/prompts/demo_chains.json
//! made by the same video as the window, without it, into mp4 files, and beside them run.json: the configuration and
//! the flags of the run, the packages' manifest and the placement of the calibration, so that every video says what
//! made it.
//!
//! A chain begins with a new video and goes on with continuations ("same") and cuts ("scene"), each prompt held for
//! some chunks. A step is a whole "text", or a scene card ("card": the subject and the place) with an "action" and a
//! "light"; card and light are carried over from the step before, as the director builds a continuation. A chain can
//! also be a line of LongLive 1.0's interactive_example.jsonl ("ref": "<file>#<line>").

use std::path::Path;

use live_protocol::Cut;
use serde_json::Value;

use crate::prompts::Step;
use crate::record::write_run;
#[cfg(test)]
use crate::prompts::chain_steps;

/// Today's date and time in UTC as yyyy-mm-dd_hhmm, the name of a run's folder.
fn stamp() -> String {
    let t = crate::clock::Utc::now();
    format!("{:04}-{:02}-{:02}_{:02}{:02}", t.year, t.month, t.day, t.hour, t.minute)
}

/// A new folder for one run: `directory` of the offline config ("outputs/..." goes under
/// ~/Documents/Experiments/DIT, anything else is relative to the repository), then <time>-<process>.
fn run_folder(directory: &Path) -> crate::Result<std::path::PathBuf> {
    let home = std::path::PathBuf::from(std::env::var("USERPROFILE")?);
    let base = if let Ok(relative) = directory.strip_prefix("outputs") {
        home.join("Documents/Experiments/DIT/outputs").join(relative)
    } else { crate::root().join(directory) };
    let out = base.join(format!("{}-{}", stamp(), std::process::id()));
    std::fs::create_dir_all(&out)?;
    Ok(out)
}

/// The first prompt of an interactive run: the configured one, or the first to arrive.
fn first_prompt(args: &crate::Args, inbox: &crate::prompts::Inbox) -> crate::Result<crate::Prompt> {
    inbox.listen(live_protocol::PORT)?;
    Ok(inbox.first(args.pipeline.generate.prompts.initial(), Cut::New, || false).expect("never stops"))
}

/// The folder of one point of generate.rope_sweep: its table set into the packages, the seed again, its name.
fn sweep_folder(args: &crate::Args, video: &mut crate::Video, m: crate::config::SweepPoint, out: &Path)
                -> crate::Result<std::path::PathBuf> {
    let rope = crate::rope::with_point(&args.pipeline.export.rope, m);
    if video.m.hw_rows == 0 { return Err("generate.rope_sweep: these packages hold the RoPE table as a constant, export them again".into()); }
    crate::rope::apply(video, &rope)?;
    video.reseed(args.pipeline.generate.seed);
    let dir = out.join(crate::rope::point_tag(m));
    std::fs::create_dir_all(&dir)?;
    println!("[rope sweep] M height {} width {} mix {:?}", m.height, m.width, rope.ntk_pi_mix);
    Ok(dir)
}

/// The output of offline: the frames into one mp4, and into `keep` when it is given.
struct Mp4Output<'a> {
    file: &'a mut crate::mp4::Mp4,
    keep: Option<&'a mut Vec<Vec<u8>>>,
}

impl crate::generation::Output for Mp4Output<'_> {
    fn put(&mut self, frames: Vec<Vec<u8>>, _: &crate::Video, _: &str) -> crate::Result<()> {
        for frame in frames {
            self.file.write(&frame)?;
            if let Some(kept) = self.keep.as_mut() { kept.push(frame); }
        }
        Ok(())
    }
}

/// One chain into `file`: by the script, or (with the inbox and the chunks of a step) interactively. Gives the steps
/// actually made when they can differ from `steps`, and keeps the frames in `keep` when it is given.
fn make_chain<M: crate::telemetry::Probe>(generator: &mut crate::generation::Generator<M>, id: &str, steps: &[Step],
                                         mut file: crate::mp4::Mp4, interactive: Option<(&crate::prompts::Inbox, usize)>,
                                         mut keep: Option<&mut Vec<Vec<u8>>>) -> crate::Result<Option<Vec<Step>>> {
    let mut output = Mp4Output { file: &mut file, keep: keep.take() };
    let result = match interactive {
        Some((inbox, chunks)) => generator.interactive(steps[0].prompt(), inbox, Some(chunks), &mut output).map(Some),
        None => generator.script(steps, &mut output).map(|()| None),
    };
    match result {
        Ok(made) => if file.finish()? { Ok(made) } else { Err(format!("ffmpeg failed on {id}").into()) },
        Err(e) => { file.abort(); Err(e) }
    }
}

/// Every point of generate.rope_sweep (the packages loaded once, rope.rs), or the one point without a sweep.
fn sweep_points(g: &crate::config::Generate) -> Vec<Option<crate::config::SweepPoint>> {
    match &g.rope_sweep {
        Some(points) => points.iter().copied().map(Some).collect(),
        None => vec![None],
    }
}

/// One offline run: its folder, its generator and what the run.json needs of the video.
struct Offline<'a, M: crate::telemetry::Probe> {
    args: &'a crate::Args,
    out: std::path::PathBuf,
    generator: crate::generation::Generator<M>,
    argv: Vec<String>,
}

impl<'a, M: crate::telemetry::Probe> Offline<'a, M> {
    /// The folder, the generator, and the plan written before anything is made.
    fn prepare(args: &'a crate::Args, metrics: M, plan: &[crate::generation::Sequence]) -> crate::Result<Self> {
        let output = args.pipeline.generate.output.as_ref().ok_or("offline output is required")?;
        let out = run_folder(&output.directory)?;
        let generator = crate::generation::Generator::start(args, metrics)?;
        let run = Offline { args, out, generator, argv: std::env::args().collect() };
        run.record(plan)?;
        Ok(run)
    }

    /// run.json with `chains`: the plan before the run, the steps really made after it.
    fn record(&self, chains: &[crate::generation::Sequence]) -> crate::Result<()> {
        let m = &self.generator.video.m;
        write_run(self.args, &self.argv, &self.out, chains, m.fps, m.chunk * 4, m.decoder_trim)
    }

    /// Whether the descent's metrics want the frames of the first chain to compare with the reference's.
    fn measuring(&self) -> bool {
        self.generator.video.descent().is_some_and(|d| d.measures())
    }

    /// Every chain, once per point of the sweep. Gives the steps really made (of the first point) and, when
    /// measuring, the frames of the first chain.
    fn make_chains(&mut self, chains: &[crate::generation::Sequence], inbox: Option<&crate::prompts::Inbox>)
                   -> crate::Result<(Vec<crate::generation::Sequence>, Vec<Vec<u8>>)> {
        let (args, measuring) = (self.args, self.measuring());
        let (h, w, fps) = (self.generator.video.m.height, self.generator.video.m.width, self.generator.video.m.fps);
        let crf = args.pipeline.generate.output.as_ref().ok_or("offline output is required")?.crf;
        let (mut actual, mut captured) = (Vec::new(), Vec::new());
        for (point_index, point) in sweep_points(&args.pipeline.generate).iter().enumerate() {
            let folder = match point {
                Some(m) => sweep_folder(args, &mut self.generator.video, *m, &self.out)?,
                None => self.out.clone(),
            };
            for (index, (id, steps)) in chains.iter().enumerate() {
                let path = folder.join(format!("{id}.mp4"));
                let file = crate::mp4::Mp4::create(h, w, fps, crf, &path)?;
                let keep = if measuring && index == 0 && point_index == 0 { Some(&mut captured) } else { None };
                let made = make_chain(&mut self.generator, id, steps, file, inbox.map(|i| (i, args.chunks)), keep)?;
                if point_index == 0 { actual.push((id.clone(), made.unwrap_or_else(|| steps.clone()))); }
                println!("{}", path.display());
            }
        }
        Ok((actual, captured))
    }

    /// kv_write.json and, when the run was measured for the descent, descent.json beside the videos.
    fn write_reports(&self, first_chain: &str, captured: &[Vec<u8>]) -> crate::Result<()> {
        let g = &self.args.pipeline.generate;
        if let Some(report) = self.generator.video.kv_write() {
            std::fs::write(self.out.join("kv_write.json"), serde_json::to_vec_pretty(&report.json())?)?;
        }
        if let Some(descent) = self.generator.video.descent().filter(|d| d.measures()) {
            let size = (self.generator.video.m.height, self.generator.video.m.width);
            crate::descent::write(&self.out, descent, g.descent.as_ref().and_then(|d| d.reference.as_deref()),
                                  first_chain, size, captured)?;
        }
        Ok(())
    }
}

/// The chains `ids` of configs/prompts/demo_chains.json (all of them when empty) into
/// ~/Documents/Experiments/DIT/outputs/demo_chains/<time>/<id>.mp4, with run.json beside them.
pub fn run<M: crate::telemetry::Probe>(args: &crate::Args, mut sequences: Vec<crate::generation::Sequence>, metrics: M) -> crate::Result<()> {
    let mut offline = Offline::prepare(args, metrics, &sequences)?;

    // an interactive run is one chain, begun by its first prompt
    let inbox = crate::prompts::Inbox::default();
    let interactive = args.pipeline.generate.prompts.interactive();
    if interactive {
        let first = first_prompt(args, &inbox)?;
        sequences.push(("interactive".into(), vec![Step::of(first, args.chunks)]));
    }

    let (actual, captured) = offline.make_chains(&sequences, interactive.then_some(&inbox))?;
    offline.record(&actual)?;
    offline.write_reports(sequences.first().map_or("", |(id, _)| id.as_str()), &captured)?;
    println!("{}", offline.out.display());
    offline.generator.finish_metrics()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn step(cut: Cut, text: &str, chunks: usize) -> Step {
        Step { cut, text: text.into(), chunks }
    }

    #[test]
    fn a_step_keeps_the_card_and_the_light_of_the_one_before() {
        let chain = json!({"camera": "Medium close-up shot, static camera", "steps": [
            {"cut": "new", "card": "A red fox sits in the snow.", "action": "It turns its head.", "light": "day time"},
            {"action": "Snow begins to fall.", "chunks": 6},
            {"action": "It lies down.", "light": "sunset, warm light"},
            {"cut": "scene", "card": "The fox sleeps by a fireplace.", "action": "Flames flicker."}]});
        assert_eq!(chain_steps(&chain, 8, Path::new(".")).unwrap(), [
            step(Cut::New, "A red fox sits in the snow. It turns its head. Medium close-up shot, static camera, day time.", 8),
            step(Cut::Same, "A red fox sits in the snow. Snow begins to fall. Medium close-up shot, static camera, day time.", 6),
            step(Cut::Same, "A red fox sits in the snow. It lies down. Medium close-up shot, static camera, sunset, warm light.", 8),
            step(Cut::Scene, "The fox sleeps by a fireplace. Flames flicker. Medium close-up shot, static camera, sunset, warm light.", 8),
        ]);
    }

    #[test]
    fn a_whole_text_is_taken_as_it_is() {
        let chain = json!({"chunks": 4, "steps": [{"cut": "new", "text": "A teacup pours water."}, {"text": "Wine."}]});
        assert_eq!(chain_steps(&chain, 8, Path::new(".")).unwrap(),
                   [step(Cut::New, "A teacup pours water.", 4), step(Cut::Same, "Wine.", 4)]);
    }

    #[test]
    fn a_line_of_longlive_is_a_chain_begun_anew() {
        let dir = std::env::temp_dir().join(format!("live-chain-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("i.jsonl"), "{\"prompts\": [\"a\", \"b\"]}\n{\"prompts\": [\"c\", \"d\", \"e\"]}\n").unwrap();
        let steps = chain_steps(&json!({"ref": "i.jsonl#2"}), 8, &dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(steps, [step(Cut::New, "c", 8), step(Cut::Same, "d", 8), step(Cut::Same, "e", 8)]);
    }

    #[test]
    fn every_chain_of_the_repository_builds_and_begins_anew() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let pool: Value = serde_json::from_str(&std::fs::read_to_string(root.join("configs/prompts/demo_chains.json"))
            .unwrap()).unwrap();
        let chunks = pool["chunks"].as_u64().unwrap() as usize;
        for chain in pool["chains"].as_array().unwrap() {
            let steps = chain_steps(chain, chunks, &root).unwrap();
            assert_eq!(steps[0].cut, Cut::New, "{}", chain["id"]);
            assert!(steps[1..].iter().all(|s| s.cut != Cut::New && s.chunks >= 6), "{}", chain["id"]);
        }
    }
}
