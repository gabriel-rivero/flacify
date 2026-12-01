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

export type PlayerState = {
  title: string | null;
  artist: string | null;
  position_secs: number;
  duration_secs: number;
  playing: boolean;
  enhanced: boolean;
  has_enhanced: boolean;
  blocked: string | null;
  error: string | null;
};

export type ConfigView = {
  music_folder: string | null;
};

/** `3:42`, or `--:--` when the track states no length. */
export function clock(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds) || seconds < 0) return "--:--";
  const whole = Math.floor(seconds);
  const minutes = Math.floor(whole / 60);
  const rest = whole % 60;
  return `${minutes}:${rest.toString().padStart(2, "0")}`;
}
