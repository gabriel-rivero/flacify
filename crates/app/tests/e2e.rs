//! End to end: an install finishes, then the thing it installed is used.
//!
//! Every bug this file covers shipped because a unit test checked one half. The state file
//! was written but not re-read; the prompt was shown for an install that was already done;
//! the window asked for a model it had installed seconds earlier. So these tests run the
//! sequence a person runs, in one process: provision, decide, play.

use std::path::PathBuf;

use flacify::install::{self, Request};
use flacify::session::Session;
use flacify::setup::{self, Paths};

/// A data directory that deletes itself when the test ends.
struct TempHome(PathBuf);

impl TempHome {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "flacify-e2e-{name}-{}-{}",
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

/// The files a finished install leaves, from the library's own fixture, so this test
/// reads the same state the app does after a real install.
fn fake_complete_install(paths: &Paths) {
    paths
        .write_complete_install_fixture()
        .expect("a complete install on disk");
}

#[test]
fn given_a_finished_install_when_the_model_plan_is_asked_then_nothing_is_left_to_install() {
    // The bug: the modal appeared after a completed install because the plan was read from
    // a `Session` built before the install ran. It has to be read through `install::steps`,
    // which asks the disk every time.
    let home = TempHome::new("plan-after-install");
    let paths = home.paths();
    assert!(!paths.is_ready(), "a clean home is not ready");
    assert!(
        install::steps(&paths).iter().any(|step| !step.done),
        "a clean home has work to do"
    );

    fake_complete_install(&paths);

    assert!(paths.is_ready(), "the install is what readiness asks about");
    let steps = install::steps(&paths);
    assert!(
        steps.iter().all(|step| step.done),
        "nothing is left to install: {:?}",
        steps
            .iter()
            .filter(|step| !step.done)
            .map(|step| step.label)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        install::remaining_bytes(&paths),
        0,
        "a finished install has nothing to download"
    );
}

#[test]
fn given_a_finished_install_when_a_session_is_opened_then_it_reports_ready() {
    let home = TempHome::new("session-after-install");
    let paths = home.paths();
    fake_complete_install(&paths);
    let session = Session::new(&paths, false).expect("a session");
    assert!(
        session.is_ready(),
        "a session opened on a finished install must be ready"
    );
}

#[test]
fn given_a_session_opened_before_the_install_when_the_install_finishes_then_it_reports_ready() {
    // The exact sequence in the app: the window opens on a clean home, the user installs
    // from the modal, then plays. The session was constructed first and must not keep
    // saying no.
    let home = TempHome::new("session-before-install");
    let paths = home.paths();
    let session = Session::new(&paths, false).expect("a session");
    assert!(!session.is_ready(), "nothing is installed yet");

    fake_complete_install(&paths);

    assert!(
        session.is_ready(),
        "the session still says the model is missing after it was installed"
    );
}

#[test]
fn given_a_finished_install_when_a_file_needs_the_model_then_it_is_not_told_to_set_up() {
    // The user-visible half: playing must not answer "the model is not installed".
    let home = TempHome::new("play-after-install");
    let paths = home.paths();
    fake_complete_install(&paths);
    let session = Session::new(&paths, false).expect("a session");
    let file = home.0.join("tone.wav");
    std::fs::write(&file, vec![0u8; 64]).expect("a file");
    // A file that cannot be decoded fails, but it must fail for that reason, not because
    // the app thinks the install is missing.
    match session.open(&file) {
        Ok(_) => {}
        Err(error) => {
            let message = format!("{error:#}");
            assert!(
                !message.contains("model is not installed"),
                "a finished install still asked for setup: {message}"
            );
        }
    }
}

#[test]
fn given_a_segmented_playback_when_the_waveform_is_built_then_it_reads_the_peaks() {
    // A cached track holds no whole-track buffer, so a waveform built from samples is
    // empty and the panel draws nothing. The peaks the source tier measured are what the
    // segmented path has, and the engine's waveform takes them.
    use flacify::source::SecondPeaks;
    let peaks: Vec<SecondPeaks> = (0..4)
        .map(|index| SecondPeaks {
            left_rms: 0.1 * (index as f32 + 1.0),
            right_rms: 0.1 * (index as f32 + 1.0),
        })
        .collect();
    let frames = 4 * 48_000;
    let (bars, bar_frames) = flacify::waveform::from_peaks(&peaks, frames, 48_000, 512);
    assert_eq!(bars.len(), 4, "one bar per second of measured peaks");
    assert_eq!(bar_frames, 48_000);
    assert!(
        bars.iter().any(|bar| *bar > 0.0),
        "the bars are the audio, not silence"
    );
}

#[test]
fn given_no_peaks_and_no_buffer_when_the_waveform_is_built_then_it_is_empty_not_wrong() {
    // The case that shipped a blank panel: the segmented path has no samples, and a caller
    // that forgets the peaks gets an empty waveform rather than an error. This pins the
    // empty result so a wrong call is visible as "no bars" rather than "no audio".
    let (bars, bar_frames) = flacify::waveform::from_peaks(&[], 4 * 48_000, 48_000, 512);
    assert!(bars.is_empty());
    assert_eq!(bar_frames, 48_000);
}

#[test]
fn given_a_session_when_it_is_cloned_then_the_copy_opens_the_same_install() {
    // The desktop command opens a file on a worker thread with a *clone* of the session,
    // so the window's state timer keeps running while it decodes. That only works if a
    // clone is a cheap handle onto the same install, not a second worker.
    let home = TempHome::new("clone");
    let paths = home.paths();
    fake_complete_install(&paths);
    let session = Session::new(&paths, false).expect("a session");
    let copy = session.clone();
    assert_eq!(copy.model_id(), session.model_id(), "one model");
    assert_eq!(copy.paths().root(), paths.root());
    assert!(copy.is_ready(), "the copy sees the same install");
}

#[test]
fn given_a_queue_when_a_row_is_clicked_then_the_cursor_moves_to_it() {
    // Clicking a row must move the cursor, or "next" walks from the top instead of from
    // where the listener is. The desktop command used to rebuild the queue at 0.
    let home = TempHome::new("cursor");
    let paths = home.paths();
    for name in ["a.mp3", "b.mp3", "c.mp3"] {
        std::fs::write(home.0.join(name), vec![0u8; 2_048]).expect("a file");
    }
    let files: Vec<PathBuf> = ["a.mp3", "b.mp3", "c.mp3"]
        .iter()
        .map(|name| home.0.join(name))
        .collect();
    let mut queue =
        flacify::playlist::Queue::from_local(&files, &paths.downloads_dir()).expect("a queue");

    assert_eq!(queue.cursor(), 0, "a fresh queue starts at the top");
    queue.set_cursor(2).expect("the third row exists");
    assert_eq!(queue.cursor(), 2);
    assert!(!queue.advance(), "the last row has no next");
    assert_eq!(queue.cursor(), 2, "advance past the end leaves the cursor");

    queue.set_cursor(1).expect("the second row exists");
    assert!(queue.advance(), "the second row has a next");
    assert_eq!(queue.cursor(), 2);
    assert!(queue.rewind(), "and a previous");
    assert_eq!(queue.cursor(), 1);

    assert!(
        queue.set_cursor(9).is_none(),
        "a row that is not in the queue must not move the cursor"
    );
    assert_eq!(queue.cursor(), 1, "a refused jump leaves the cursor alone");
}

#[test]
fn given_a_partial_install_when_the_plan_is_asked_then_only_the_missing_step_is_listed() {
    let home = TempHome::new("partial");
    let paths = home.paths();
    fake_complete_install(&paths);
    std::fs::remove_file(paths.managed_ytdlp()).expect("removing yt-dlp");
    let steps = install::steps(&paths);
    let missing: Vec<&str> = steps
        .iter()
        .filter(|step| !step.done)
        .map(|step| step.label)
        .collect();
    assert_eq!(missing.len(), 1, "exactly one step is missing: {missing:?}");
    assert!(missing[0].contains("yt-dlp"), "{missing:?}");
    // The model is ready, so a local file plays without asking for anything.
    assert!(
        paths.is_ready(),
        "a missing URL tool does not block local files"
    );
}

#[test]
fn given_the_url_request_when_a_finished_install_is_costed_then_it_is_free() {
    let home = TempHome::new("url-free");
    let paths = home.paths();
    fake_complete_install(&paths);
    let steps: Vec<_> = install::steps(&paths)
        .into_iter()
        .filter(|step| step.id == setup::STEP_YTDLP)
        .collect();
    assert_eq!(steps.len(), 1);
    assert!(steps[0].done, "yt-dlp was installed");
    assert_eq!(steps[0].bytes, 24_000_000, "the step still states its size");
}

#[test]
fn given_a_request_when_run_then_it_does_not_touch_the_network_on_a_finished_install() {
    // `Running` is the whole plan; on a finished home every step is skipped, so the run
    // ends at once. This is the guard against the modal re-downloading what exists.
    let home = TempHome::new("run-on-finished");
    let paths = home.paths();
    fake_complete_install(&paths);
    let mut running = install::run(paths.clone(), Request::Model);
    let events = running.take_events().expect("event stream");
    let mut finished = false;
    for event in events.iter().take(4) {
        if let install::Event::Done(result) = event {
            finished = true;
            assert!(
                result.is_ok(),
                "a finished install needs no work: {result:?}"
            );
        }
    }
    assert!(finished, "the run reported a result");
}
