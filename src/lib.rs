use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

pub const DESIGN_PROMPT: &str = include_str!("prompt.txt");
pub const HEAD_STAGE_PROMPT: &str = include_str!("prompt_head.txt");
pub const BODY_STAGE_PROMPT: &str = include_str!("prompt_body.txt");
pub const REFINE_STAGE_PROMPT: &str = include_str!("prompt_refine.txt");

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("YSM worker I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("YSM worker exceeded timeout")]
    Timeout,
    #[error("YSM engine did not produce a validated ZIP")]
    InvalidDesign,
    #[error("YSM reference analyzer failed")]
    AnalysisFailed,
}

/// Quantitative summary extracted from a character 3-view turnaround image (4 fields, Rule of 4).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RefAnalysis {
    pub view_count: usize,
    pub front_width_u: f64,
    pub palette: Vec<String>,
    pub summary: String,
}

fn engine_root() -> PathBuf {
    std::env::var_os("YSM_ENGINE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("./ysm-engine"))
}

async fn invoke_script(script: &str, stdin_bytes: &[u8]) -> Result<Vec<u8>, Error> {
    let root = engine_root();
    let mut child = Command::new(root.join(".venv/bin/python"))
        .arg(root.join(script))
        .env_clear()
        .env("PYTHONUTF8", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(stdin_bytes).await?;
    }
    let output = child.wait_with_output().await?;
    if !output.status.success() {
        return Err(Error::InvalidDesign);
    }
    Ok(output.stdout)
}

/// Compile a model's structured design using the configured YSM AI Engine worker.
pub async fn package_design(reply: &str) -> Result<Vec<u8>, Error> {
    let out = tokio::time::timeout(
        Duration::from_secs(35),
        invoke_script("generate.py", reply.as_bytes()),
    )
    .await
    .map_err(|_| Error::Timeout)??;
    if !out.starts_with(b"PK\x03\x04") {
        return Err(Error::InvalidDesign);
    }
    Ok(out)
}

/// Extract quantitative 3-view silhouette proportions and palette colors via `ysm_engine.analyze_ref`.
pub async fn analyze_reference(image_bytes: &[u8]) -> Result<RefAnalysis, Error> {
    if image_bytes.is_empty() || image_bytes.len() > 8 * 1024 * 1024 {
        return Err(Error::AnalysisFailed);
    }
    let out = tokio::time::timeout(
        Duration::from_secs(15),
        invoke_script("analyze_input.py", image_bytes),
    )
    .await
    .map_err(|_| Error::Timeout)?
    .map_err(|_| Error::AnalysisFailed)?;
    serde_json::from_slice(&out).map_err(|_| Error::AnalysisFailed)
}

/// Extract the rendered `renders/turnaround.png` bytes from a compiled YSM ZIP for Stage 3 vision self-check.
pub async fn extract_turnaround_png(zip_bytes: &[u8]) -> Result<Vec<u8>, Error> {
    if !zip_bytes.starts_with(b"PK\x03\x04") {
        return Err(Error::InvalidDesign);
    }
    let out = tokio::time::timeout(
        Duration::from_secs(10),
        invoke_script("extract_render.py", zip_bytes),
    )
    .await
    .map_err(|_| Error::Timeout)??;
    if !out.starts_with(b"\x89PNG") {
        return Err(Error::InvalidDesign);
    }
    Ok(out)
}
