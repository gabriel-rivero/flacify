//! The install prompts, without a window and without a network.
//!
//! What matters here is the contract the modal depends on: which steps a request covers,
//! which of them are already done, and that the yt-dlp prompt is small when the model
//! prompt is not. A real download is not exercised: these tests never touch the network.

use std::path::PathBuf;

use flacify::install::{self, Request};
use flacify::setup::{self, Paths};

/// A data directory that deletes itself when the test ends.
struct TempHome(PathBuf);

impl TempHome {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "flacify-install-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|elapsed| elapsed.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("a temp home");
        Self(root)
    }

    fn paths(&self) -> Paths {
        Paths::at(self.0.clone())
    }
}

impl Drop for TempHome {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn given_a_clean_home_when_the_model_steps_are_listed_then_every_required_step_is_there() {
    let home = TempHome::new("model-steps");
    let paths = home.paths();
    let steps = install::steps(&paths);
    let required = setup::plan().iter().filter(|step| step.required).count();
    assert_eq!(
        steps.iter().filter(|step| step.required).count(),
        required,
        "the model install must offer every step the model needs"
    );
    assert!(
        steps.iter().all(|step| !step.done),
        "nothing is done in a clean home"
    );
}

#[test]
fn given_a_clean_home_when_the_url_prompt_is_costed_then_it_is_only_yt_dlp() {
    let home = TempHome::new("url-steps");
    let paths = home.paths();
    let steps = install::steps(&paths)
        .into_iter()
        .filter(|step| step.id == setup::STEP_YTDLP)
        .collect::<Vec<_>>();
    assert_eq!(steps.len(), 1, "the url prompt is one step");
    // The point of a separate prompt: playing a URL must not cost the whole plan.
    let whole: u64 = install::steps(&paths)
        .into_iter()
        .map(|step| step.bytes)
        .sum();
    assert!(
        steps[0].bytes * 20 < whole,
        "yt-dlp is {} bytes against {} for the plan; that is not a small prompt",
        steps[0].bytes,
        whole
    );
}

#[test]
fn given_a_clean_home_when_the_remaining_size_is_asked_then_it_is_the_whole_plan() {
    let home = TempHome::new("remaining");
    let paths = home.paths();
    let expected: u64 = setup::plan().iter().map(|step| step.bytes).sum();
    assert_eq!(install::remaining_bytes(&paths), expected);
}

#[test]
fn given_a_home_with_a_recorded_step_but_no_output_when_asked_then_it_is_not_done() {
    // A recorded step is not a done step: the installer also checks the output is on
    // disk, which is what makes a half-deleted install re-download rather than pass.
    let home = TempHome::new("recorded");
    let paths = home.paths();
    let state = format!("{{\"version\": 1, \"done\": [\"{}\"]}}", setup::STEP_YTDLP);
    std::fs::write(paths.state_file(), state).expect("a state file");
    assert!(
        !paths.is_step_done(setup::STEP_YTDLP),
        "a recorded step whose output is missing must not count as done"
    );
    let left = install::remaining_bytes(&paths);
    assert!(
        left > 0,
        "the plan still has work when an output is missing"
    );
}

#[test]
fn given_the_two_requests_when_named_then_they_are_not_the_same_plan() {
    let home = TempHome::new("requests");
    let paths = home.paths();
    let model = install::steps(&paths)
        .into_iter()
        .filter(|step| Request::Model == Request::Model || step.id == setup::STEP_YTDLP)
        .count();
    let url = install::steps(&paths)
        .into_iter()
        .filter(|step| step.id == setup::STEP_YTDLP)
        .count();
    assert!(model > url, "the model plan is larger than the URL plan");
}

#[test]
fn given_a_missing_sidecar_when_the_plan_is_costed_then_the_step_is_needed_at_zero_bytes() {
    // The dead end the modal hit: after an app update the embedded sidecar sources no longer
    // match the receipt, so the worker step has to run — but it downloads nothing. A front
    // end that gates the prompt on `bytes > 0` hides it and leaves the user with an error
    // and no way to repair the install. `needed` is the signal; the byte total is not.
    let home = TempHome::new("zero-byte-step");
    let paths = home.paths();
    paths
        .write_complete_install_fixture()
        .expect("a complete install on disk");
    std::fs::remove_file(paths.worker_script()).expect("removing the embedded sidecar source");

    let worker = install::steps(&paths)
        .into_iter()
        .find(|step| step.label == "sidecar sources")
        .expect("a worker step");
    assert!(!worker.done, "a missing sidecar source is not done");
    assert_eq!(worker.bytes, 0, "the embedded sidecar downloads nothing");
    assert!(
        !paths.is_ready(),
        "an install missing the sidecar is not ready, even with nothing to download"
    );
}
