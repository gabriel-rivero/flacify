//! The one place the app talks to the Windows console.
//!
//! The player is built as a GUI-subsystem binary (`windows_subsystem = "windows"` in
//! `main.rs`) so a launch from Explorer or the Start menu does not put a terminal behind the
//! window. The cost is that a GUI process starts with no console at all, which would make
//! `flacify probe song.mp3` print into nothing when run from a terminal. So at startup the
//! app attaches to the parent's console when there is one and rebinds stdout/stderr to it;
//! a double-click has no parent console, the attach fails quietly, and the CLI output stays
//! where the window is.
//!
//! Children inherit the console decision, so they are given `CREATE_NO_WINDOW`
//! (`process.rs`, `infer/python.rs`): without it `python.exe`, `yt-dlp` or `taskkill`
//! allocates a fresh console of its own, and the terminal the player was supposed to lose
//! comes back as a flash on every render and every fetch.

/// Whether this process has a console attached, decided at [`attach_parent_console`].
static HAS_CONSOLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Reattach to the terminal that launched us, if any. Call once, first thing in `main`,
/// before the tracing subscriber is installed: the writer choice depends on the answer.
pub fn attach_parent_console() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Console::{AttachConsole, ATTACH_PARENT_PROCESS};

        // A shell that launched us may already have given us a stdout: the console itself, or
        // a file/pipe when the output is redirected (`flacify probe x > out.txt`). In that
        // case the handle is valid and must be left alone — rebinding it to `CONOUT$` would
        // send the output to the terminal and lose the redirect. Only a launch with no handle
        // at all (Explorer, Start menu) has to borrow the parent's console, and only when a
        // parent has one.
        if std_handle_present() {
            HAS_CONSOLE.store(true, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        // SAFETY: `AttachConsole` has no preconditions beyond a valid process id constant; a
        // failure (no parent console) is reported and means the GUI stays silent.
        if unsafe { AttachConsole(ATTACH_PARENT_PROCESS) } != 0 {
            rebind_std_streams();
            HAS_CONSOLE.store(true, std::sync::atomic::Ordering::Relaxed);
            // The parent's shell prompts for its next command as soon as we attach; a blank
            // line keeps our output off the end of that prompt.
            eprintln!();
        }
    }
    #[cfg(not(windows))]
    {
        // A unix process launched from a GUI has a console handle already (often /dev/null);
        // there is nothing to reattach, so stdout/stderr work as they always did.
        HAS_CONSOLE.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether the process already owns a usable stdout handle.
///
/// `GetStdHandle` returns null or `INVALID_HANDLE_VALUE` when the launch gave no standard
/// stream, which is the Explorer/Start-menu case and the only one that needs a rebind.
#[cfg(windows)]
fn std_handle_present() -> bool {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Console::{GetStdHandle, STD_OUTPUT_HANDLE};

    // SAFETY: `GetStdHandle` reads a per-process table entry; any return value is a plain
    // integer that is only compared, never dereferenced.
    let handle = unsafe { GetStdHandle(STD_OUTPUT_HANDLE) };
    !handle.is_null() && handle != INVALID_HANDLE_VALUE
}

/// Whether stdout/stderr reach a terminal worth writing to. A GUI launch has none.
pub fn has_console() -> bool {
    HAS_CONSOLE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Point stdout and stderr at the freshly attached console.
///
/// Reopening `CONOUT$` is what makes Rust's existing `println!`/`eprintln!` land in the
/// terminal: after `AttachConsole` the process has a console, but its inherited standard
/// handles are still null and `println!` would keep discarding bytes.
#[cfg(windows)]
fn rebind_std_streams() {
    use std::fs::OpenOptions;
    use std::io::Write;
    use std::os::windows::io::AsRawHandle;

    use windows_sys::Win32::System::Console::{SetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE};

    // Both handles point at the same device; two opens give two independent, valid handles
    // so redirecting one does not disturb the other.
    for (name, handle) in [
        ("CONOUT$", STD_OUTPUT_HANDLE),
        ("CONOUT$", STD_ERROR_HANDLE),
    ] {
        let Ok(file) = OpenOptions::new().write(true).open(name) else {
            continue;
        };
        // SAFETY: `file` owns a valid console handle for the life of this call; `SetStdHandle`
        // takes it by value and the console device does not close on a drop of the wrapper.
        unsafe { SetStdHandle(handle, file.as_raw_handle() as _) };
        std::mem::forget(file);
    }
    let _ = std::io::stdout().flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn given_the_platform_module_when_loaded_then_it_reports_a_console_decision() {
        // The flag starts false; `attach_parent_console` (not called here, because it would
        // bind this test process to a console) is the only writer. This pins that `has_console`
        // is readable before any setup.
        let _ = has_console();
    }
}
