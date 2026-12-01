//! Per-bar RMS of the original, on a bar grid that never goes below one second or above a
//! fixed bar count.
//!
//! Drawing is presentation; this is the part that must not allocate the whole track to
//! describe it.

use crate::source::SecondPeaks;

/// No more waveform bars than this; a pixel is narrower than a bar worth drawing.
pub const MAX_BARS: usize = 512;

/// Per-bar RMS of an interleaved buffer, normalized to its loudest bar.
///
/// Bars are at least one second long and never more than `max_bars`, so a long track loses
/// per-second detail rather than drawing sub-pixel bars. Returns the bars and the frames
/// each one covers.
pub fn bars(
    interleaved: &[f32],
    channels: usize,
    sample_rate: u32,
    max_bars: usize,
) -> (Vec<f32>, usize) {
    let channels = channels.max(1);
    let rate = sample_rate.max(1) as usize;
    let frames = interleaved.len() / channels;
    if frames == 0 || max_bars == 0 {
        return (Vec::new(), rate);
    }
    let bar_frames = rate.max(frames.div_ceil(max_bars)).max(1);
    let bars = frames.div_ceil(bar_frames);
    let mut out = Vec::with_capacity(bars);
    for bar in 0..bars {
        let start = bar * bar_frames;
        let end = ((bar + 1) * bar_frames).min(frames);
        let mut sum = 0.0f64;
        for frame in start..end {
            let base = frame * channels;
            for channel in 0..channels {
                let sample = f64::from(interleaved[base + channel]);
                sum += sample * sample;
            }
        }
        let count = (end - start) * channels;
        out.push((sum / count.max(1) as f64).sqrt() as f32);
    }
    normalize(&mut out);
    (out, bar_frames)
}

/// Scale the bars so the loudest is 1.0; silence stays silence rather than being amplified.
fn normalize(bars: &mut [f32]) {
    let peak = bars.iter().copied().fold(0.0f32, f32::max);
    if peak > 1e-6 {
        for value in bars.iter_mut() {
            *value = (*value / peak).clamp(0.0, 1.0);
        }
    }
}

/// The waveform for one playback: the source tier's peaks when the track plays as
/// segments, the whole-track buffer otherwise.
pub fn for_playback(
    frames: usize,
    channels: usize,
    sample_rate: u32,
    original: &[f32],
    peaks: &[SecondPeaks],
) -> (Vec<f32>, usize) {
    if peaks.is_empty() {
        return bars(original, channels, sample_rate, MAX_BARS);
    }
    from_peaks(peaks, frames, sample_rate, MAX_BARS)
}

/// Per-bar RMS from the source tier's one-second peaks, on the same bar grid as [`bars`].
///
/// Reads two numbers per second instead of the whole track, weighting each bar by the
/// seconds it covers. The tier measures one peak per [`flacify_core::SAMPLE_RATE`] frames.
pub fn from_peaks(
    peaks: &[SecondPeaks],
    frames: usize,
    sample_rate: u32,
    max_bars: usize,
) -> (Vec<f32>, usize) {
    let rate = sample_rate.max(1) as usize;
    if frames == 0 || max_bars == 0 || peaks.is_empty() {
        return (Vec::new(), rate);
    }
    let peak_frames = flacify_core::SAMPLE_RATE as usize;
    let bar_frames = rate.max(frames.div_ceil(max_bars)).max(1);
    let bars = frames.div_ceil(bar_frames);
    let mut out = Vec::with_capacity(bars);
    for bar in 0..bars {
        let start = bar * bar_frames;
        let end = ((bar + 1) * bar_frames).min(frames);
        let first = start / peak_frames;
        let last = ((end - 1) / peak_frames).min(peaks.len() - 1);
        let mut energy = 0.0f64;
        let mut covered = 0.0f64;
        for (index, peak) in peaks.iter().enumerate().take(last + 1).skip(first) {
            let second_start = index * peak_frames;
            let second_end = second_start.saturating_add(peak_frames).min(frames);
            let overlap = end.min(second_end).saturating_sub(start.max(second_start)) as f64;
            if overlap <= 0.0 {
                continue;
            }
            let left = f64::from(peak.left_rms);
            let right = f64::from(peak.right_rms);
            energy += overlap * (left * left + right * right) / 2.0;
            covered += overlap;
        }
        out.push(match covered > 0.0 {
            true => (energy / covered).sqrt() as f32,
            false => 0.0,
        });
    }
    normalize(&mut out);
    (out, bar_frames)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alloc_counter;

    #[test]
    fn given_quiet_then_loud_audio_when_analysed_then_the_bars_follow_it() {
        // Four seconds of stereo: -20 dBFS for two seconds, then -6 dBFS.
        let mut buffer = Vec::with_capacity(48_000 * 4 * 2);
        for frame in 0..48_000 * 4 {
            let amplitude = if frame < 48_000 * 2 { 0.1 } else { 0.5 };
            buffer.push(amplitude);
            buffer.push(amplitude);
        }
        let (bars, bar_frames) = bars(&buffer, 2, 48_000, MAX_BARS);
        assert_eq!(bar_frames, 48_000, "one bar per second");
        assert_eq!(bars.len(), 4);
        assert!((bars[0] - 0.2).abs() < 1e-3, "{}", bars[0]);
        assert!((bars[3] - 1.0).abs() < 1e-3, "{}", bars[3]);
        assert_eq!(bars[0], bars[1]);
        assert_eq!(bars[2], bars[3]);
    }

    #[test]
    fn given_more_seconds_than_bars_when_analysed_then_bars_do_not_exceed_the_cap() {
        // Ten minutes of silence: 600 one-second bars is more than the width can show,
        // so each bar has to cover several seconds instead of overlapping its neighbour.
        let frames = 600 * 48_000;
        let buffer = vec![0.0f32; frames * 2];
        let (bars, bar_frames) = bars(&buffer, 2, 48_000, 100);
        assert_eq!(bars.len(), 100);
        assert!(bar_frames >= 6 * 48_000, "{bar_frames}");
    }

    #[test]
    fn given_silence_when_analysed_then_the_peak_is_not_amplified_into_noise() {
        let buffer = vec![0.0f32; 48_000 * 2];
        let (bars, _) = bars(&buffer, 2, 48_000, MAX_BARS);
        assert_eq!(bars.len(), 1);
        assert_eq!(bars[0], 0.0);
    }

    #[test]
    fn given_no_frames_when_analysed_then_there_are_no_bars() {
        let (bars, bar_frames) = bars(&[], 2, 44_100, MAX_BARS);
        assert!(bars.is_empty());
        assert_eq!(bar_frames, 44_100);
    }

    /// Planar stereo whose amplitude changes once per second.
    fn stepped_planar(amplitudes: &[f32], frames: usize) -> Vec<f32> {
        let mut planar = Vec::with_capacity(frames * 2);
        for _ in 0..2 {
            for frame in 0..frames {
                planar.push(amplitudes[(frame / 48_000).min(amplitudes.len() - 1)]);
            }
        }
        planar
    }

    /// The interleaved form of [`stepped_planar`], which is what the waveform reads.
    fn stepped_interleaved(planar: &[f32], frames: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames * 2);
        for frame in 0..frames {
            out.push(planar[frame]);
            out.push(planar[frames + frame]);
        }
        out
    }

    #[test]
    fn given_peaks_measured_from_a_stepped_track_when_the_waveform_is_built_then_it_matches_the_whole_buffer(
    ) {
        let frames = 48_000 * 4;
        let planar = stepped_planar(&[0.1, 0.1, 0.5, 0.5], frames);
        let buffer = stepped_interleaved(&planar, frames);
        let peaks = crate::source::second_peaks(&planar, frames);
        let (from_peaks, peak_bar_frames) = from_peaks(&peaks, frames, 48_000, MAX_BARS);
        let (from_samples, sample_bar_frames) = bars(&buffer, 2, 48_000, MAX_BARS);
        assert_eq!(peak_bar_frames, sample_bar_frames);
        assert_eq!(from_peaks.len(), 4, "one bar per second of the track");
        assert_eq!(from_peaks.len(), from_samples.len());
        for (peak, sample) in from_peaks.iter().zip(&from_samples) {
            assert!((peak - sample).abs() < 1e-6, "{peak} against {sample}");
        }
    }

    #[test]
    fn given_bars_that_do_not_end_on_a_second_when_built_from_peaks_then_they_match_the_sample_bars(
    ) {
        // 10.5 seconds and seven bars: each bar is 72 000 frames, so most of them straddle
        // a second boundary and the weighting is what makes them agree.
        let frames = 48_000 * 10 + 24_000;
        let planar = stepped_planar(
            &[0.2, 0.4, 0.1, 0.8, 0.05, 0.6, 0.3, 0.9, 0.15, 0.7, 0.5],
            frames,
        );
        let buffer = stepped_interleaved(&planar, frames);
        let peaks = crate::source::second_peaks(&planar, frames);
        let (from_peaks, peak_bar_frames) = from_peaks(&peaks, frames, 48_000, 7);
        let (from_samples, sample_bar_frames) = bars(&buffer, 2, 48_000, 7);
        assert_eq!(peak_bar_frames, 72_000);
        assert_eq!(sample_bar_frames, peak_bar_frames);
        assert_eq!(from_peaks.len(), 7);
        assert_eq!(from_peaks.len(), from_samples.len());
        for (peak, sample) in from_peaks.iter().zip(&from_samples) {
            assert!((peak - sample).abs() < 1e-5, "{peak} against {sample}");
        }
    }

    #[test]
    fn given_a_segmented_playback_when_the_waveform_is_built_then_it_reads_the_peaks_not_the_buffer(
    ) {
        let frames = 48_000 * 2;
        let planar = stepped_planar(&[0.25, 0.5], frames);
        let peaks = crate::source::second_peaks(&planar, frames);
        // No whole-track buffer: this is the state a cache hit is in.
        let (bars, bar_frames) = for_playback(frames, 2, 48_000, &[], &peaks);
        assert_eq!(bar_frames, 48_000);
        assert_eq!(bars.len(), 2);
        assert!((bars[0] - 0.5).abs() < 1e-6, "{}", bars[0]);
        assert!((bars[1] - 1.0).abs() < 1e-6, "{}", bars[1]);
    }

    #[test]
    fn given_no_peaks_when_the_waveform_is_built_then_it_reads_the_whole_buffer() {
        let frames = 48_000;
        let planar = stepped_planar(&[0.5], frames);
        let buffer = stepped_interleaved(&planar, frames);
        let (bars, bar_frames) = for_playback(frames, 2, 48_000, &buffer, &[]);
        assert_eq!(bar_frames, 48_000);
        assert_eq!(bars.len(), 1);
        assert!((bars[0] - 1.0).abs() < 1e-6, "{}", bars[0]);
    }

    #[test]
    fn given_no_peaks_when_the_peaks_waveform_is_built_then_there_are_no_bars() {
        let (bars, bar_frames) = from_peaks(&[], 48_000, 44_100, MAX_BARS);
        assert!(bars.is_empty());
        assert_eq!(bar_frames, 44_100);
    }

    #[test]
    fn given_an_hour_of_peaks_when_the_waveform_is_built_then_it_allocates_the_bars_not_the_track()
    {
        let peaks = vec![
            SecondPeaks {
                left_rms: 0.25,
                right_rms: 0.25,
            };
            3_600
        ];
        let frames = 3_600 * 48_000;
        let ((bars, _bar_frames), allocated) =
            alloc_counter::measure(|| from_peaks(&peaks, frames, 48_000, MAX_BARS));
        let whole_track = frames * 2 * std::mem::size_of::<f32>();
        println!("waveform from an hour of peaks: {allocated} bytes, track is {whole_track} bytes");
        assert_eq!(bars.len(), MAX_BARS);
        assert!(
            allocated <= MAX_BARS * std::mem::size_of::<f32>(),
            "{allocated} bytes for {} bars",
            bars.len()
        );
        assert!(allocated * 10_000 < whole_track);
    }
}
