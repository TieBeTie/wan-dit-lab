//! run.json beside the videos of a run: what made them, so that every video says so.

use std::path::Path;

use live_protocol::Cut;
use serde_json::Value;

use crate::prompts::Step;

fn cut_name(cut: Cut) -> &'static str {
    match cut { Cut::New => "new", Cut::Same => "same", Cut::Scene => "scene" }
}

/// run.json of a run: `config` the text of its configuration file, `args` its command line, `packages` the manifest
/// of the packages, `calibration` the placement kept beside them, and each chain's steps with the second they begin
/// (a chunk is `frames_per_chunk` frames at `fps`).
pub fn snapshot(config: &str, args: &[String], packages: &str, calibration: Option<&str>,
                chains: &[(String, Vec<Step>)], fps: f64, frames_per_chunk: usize, decoder_trim: usize) -> Value {
    let parse = |t: &str| serde_json::from_str::<Value>(t).unwrap_or(Value::String(t.into()));
    let chains: serde_json::Map<String, Value> = chains.iter().map(|(id, steps)| {
        let mut frames = 0;
        let steps: Vec<Value> = steps.iter().enumerate().map(|(i, s)| {
            let begins = frames as f64 / fps;
            let made = s.chunks * frames_per_chunk;
            frames += made - if i == 0 || s.cut == Cut::New { decoder_trim.min(made) } else { 0 };
            serde_json::json!({"cut": cut_name(s.cut), "text": s.text, "chunks": s.chunks, "begins_s": begins})
        }).collect();
        (id.clone(), Value::Array(steps))
    }).collect();
    serde_json::json!({"config": parse(config), "args": args, "packages": parse(packages),
                       "calibration": calibration.map(parse), "chains": chains})
}

/// Writes run.json into `out`: written once before the chains begin, and again with the steps actually made.
pub fn write_run(args: &crate::Args, argv: &[String], out: &Path, chains: &[crate::generation::Sequence], fps: f64,
             frames_per_chunk: usize, decoder_trim: usize) -> crate::Result<()> {
    let packages = std::fs::read_to_string(args.packages().join(crate::manifest::MANIFEST))?;
    let calibration = std::fs::read_to_string(args.packages().join("calibration.json")).ok();
    let snapshot = snapshot(&args.pipeline.value().to_string(), argv, &packages, calibration.as_deref(),
                            chains, fps, frames_per_chunk, decoder_trim);
    std::fs::write(out.join("run.json"), serde_json::to_vec_pretty(&snapshot)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn step(cut: Cut, text: &str, chunks: usize) -> Step {
        Step { cut, text: text.into(), chunks }
    }

    /// run.json beside the videos: the configuration file and the flags as they were, the packages' manifest, where
    /// the calibration put every resource, and the prompts of every chain with the second each one begins.
    #[test]
    fn a_run_keeps_what_made_it() {
        let steps = [step(Cut::New, "a fox", 8), step(Cut::Scene, "a beach", 6)];
        let run = snapshot(r#"{"mode": "offline", "seed": 0}"#, &["live".into(), "--chains".into(), "fox".into()],
                           r#"{"height": 512, "kernels": "sage"}"#, Some(r#"{"weights": "disk"}"#),
                           &[("fox".into(), steps.to_vec())], 24.0, 32, 3);
        assert_eq!(run["config"]["mode"], "offline");
        assert_eq!(run["args"], json!(["live", "--chains", "fox"]));
        assert_eq!(run["packages"]["height"], 512);
        assert_eq!(run["calibration"]["weights"], "disk");
        assert_eq!(run["chains"]["fox"][1], json!({"cut": "scene", "text": "a beach", "chunks": 6,
                                                    "begins_s": (8.0 * 32.0 - 3.0) / 24.0}));
    }

    #[test]
    fn prompt_times_follow_encoded_frames_including_decoder_warmup() {
        let steps = [step(Cut::New, "a", 1), step(Cut::Same, "b", 1),
                     step(Cut::New, "c", 1), step(Cut::Same, "d", 1)];
        let run = snapshot("[]", &[], "{}", None, &[("test".into(), steps.to_vec())], 24.0, 32, 3);
        assert_eq!(run["chains"]["test"][1]["begins_s"], 29.0 / 24.0);
        assert_eq!(run["chains"]["test"][2]["begins_s"], 61.0 / 24.0);
        assert_eq!(run["chains"]["test"][3]["begins_s"], 90.0 / 24.0);
    }
}
