export type Track = {
  path: string;
  title: string;
  artist: string | null;
  album: string | null;
  duration_secs: number | null;
  /** A path relative to the asset protocol root, without a leading slash. */
  art: string | null;
};

export type Remote = {
  url: string;
  video_id: string;
  title: string;
  artist: string | null;
  duration_secs: number | null;
  thumbnail: string | null;
};

export type Scan = {
  root: string;
  tracks: Track[];
  read: number;
  kept: number;
  problems: string[];
};

/** The picture the now-playing view draws, from the engine. */
export type Cover =
  | { kind: "art"; name: string }
  | { kind: "remote"; url: string };

export type PlayerState = {
  title: string | null;
  artist: string | null;
  position_secs: number;
  duration_secs: number;
  playing: boolean;
  /** The output gain, 0.0 to 1.0 from the slider. */
  volume: number;
  enhanced: boolean;
  has_enhanced: boolean;
  blocked: string | null;
  error: string | null;
  /** What the window is waiting for, so a long open is not silence. */
  loading: string | null;
  /** The now-playing cover: embedded art by name, or a thumbnail address. */
  cover: Cover | null;
};

export type ConfigView = {
  music_folder: string | null;
  cookies_from_browser: string | null;
};

/** A YouTube failure's stable `kind` (bot_check, cookies_stale, …) and its message. */
export type UrlError = {
  kind: string;
  message: string;
};

/** A browser yt-dlp can read, whether it is installed, and whether it is the saved pick. */
export type BrowserView = {
  name: string;
  label: string;
  present: boolean;
  configured: boolean;
};

/** `3:42`, or `--:--` when the track states no length. */
export function clock(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds) || seconds < 0) return "--:--";
  const whole = Math.floor(seconds);
  const minutes = Math.floor(whole / 60);
  const rest = whole % 60;
  return `${minutes}:${rest.toString().padStart(2, "0")}`;
}
