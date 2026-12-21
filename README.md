# Video-Editing

## Boost a weak audio signal

`boost_signal.py` makes the sound in a video stronger: louder, clearer and
evenly levelled, without clipping. The picture is copied untouched, so there
is no loss of video quality.

Requires `ffmpeg` and Python 3.

```bash
python3 boost_signal.py my_video.mp4            # -> my_video_boosted.mp4
python3 boost_signal.py my_video.mp4 -o out.mp4 --target -10   # even louder
```

| Option          | Default | What it does                                              |
|-----------------|---------|-----------------------------------------------------------|
| `--target`      | `-14`   | Loudness in LUFS. Higher = louder (`-10` is very loud).   |
| `--peak`        | `-1.0`  | Ceiling for peaks in dBTP, so nothing distorts.           |
| `--no-compress` | off     | Skip the compressor and keep the natural dynamics.        |
| `--highpass`    | `80`    | Cut rumble below this frequency in Hz (`0` turns it off). |

What it does to the audio:

1. **High-pass filter** removes low hum and rumble that waste loudness.
2. **Compressor** brings quiet words up closer to the loud ones.
3. **Two-pass loudness normalization** raises everything to the target level
   while keeping peaks under the ceiling.

It prints the loudness before and after, for example:

```
Loudness : -55.35 LUFS  ->  -14.01 LUFS  (+41.3 dB)
```
