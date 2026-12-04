//! An mp4 file written through ffmpeg: raw RGB frames in, H.264 out.

use std::io::Write;
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};

/// The command line of ffmpeg that takes raw RGB frames of `height` x `width` on its input into an H.264 mp4
/// of quality `crf` (lower is better).
pub fn ffmpeg_args(height: usize, width: usize, fps: f64, crf: impl ToString, out: &Path) -> Vec<String> {
    let mut a: Vec<String> = ["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"].map(String::from).into();
    a.extend(["-s".into(), format!("{width}x{height}"), "-r".into(), format!("{fps}"), "-i".into(), "-".into()]);
    a.extend(["-c:v", "libx264", "-crf"].map(String::from));
    a.push(crf.to_string());
    a.extend(["-pix_fmt", "yuv420p"].map(String::from));
    a.push(out.display().to_string());
    a
}

/// A running ffmpeg taking frames into one file.
pub struct Mp4 {
    child: Child,
    input: ChildStdin,
}

impl Mp4 {
    pub fn create(height: usize, width: usize, fps: f64, crf: u8, out: &Path) -> std::io::Result<Mp4> {
        let mut child = Command::new("ffmpeg").args(ffmpeg_args(height, width, fps, crf, out))
            .stdin(Stdio::piped()).spawn()?;
        let input = child.stdin.take().unwrap();
        Ok(Mp4 { child, input })
    }

    pub fn write(&mut self, frame: &[u8]) -> std::io::Result<()> {
        self.input.write_all(frame)
    }

    /// Closes the file: ffmpeg finishes it and its exit says whether it did.
    pub fn finish(self) -> std::io::Result<bool> {
        let Mp4 { mut child, input } = self;
        drop(input);
        Ok(child.wait()?.success())
    }

    /// Gives the file up: ffmpeg is stopped, what it holds is not kept.
    pub fn abort(self) {
        let Mp4 { mut child, input } = self;
        drop(input);
        let _ = child.kill();
        let _ = child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_go_to_ffmpeg_as_raw_rgb() {
        let a = ffmpeg_args(512, 928, 24.0, 16, Path::new("o/fox.mp4"));
        let joined = a.join(" ");
        assert!(joined.contains("-f rawvideo -pix_fmt rgb24 -s 928x512 -r 24 -i -"), "{joined}");
        assert!(joined.contains("-crf 16 -pix_fmt yuv420p"), "{joined}");
        assert!(joined.ends_with("o/fox.mp4") || joined.ends_with("o\\fox.mp4"), "{joined}");
    }
}
