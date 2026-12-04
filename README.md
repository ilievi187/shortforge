# ShortForge

An offline tool for turning long talking videos into vertical clips. It suggests
time ranges from an SRT transcript, then renders the range you select and can
burn in the matching captions. It does not publish to YouTube or modify your
originals.

## Quick start

Python 3.9+ and FFmpeg with FFprobe, libx264 and (for captions) libass.
Export an SRT from your editor or a local transcriber such as
[whisper.cpp](https://github.com/ggml-org/whisper.cpp).

```sh
python3 shortforge.py suggest examples/talking.srt
python3 shortforge.py suggest transcript.srt --count 5 --min-seconds 30 --max-seconds 60
python3 shortforge.py render source.mp4 --start 00:01:14.500 --end 00:01:54.500 \
  --srt transcript.srt --output short-01.mp4
python3 -m unittest discover -s tests -v
```

The default suggestion mode uses timing, pauses and sentence endings,
not AI. With an already installed local Ollama model, pass `--model` to rank
the candidates by content. ShortForge sends excerpts only to Ollama at
`127.0.0.1`, does not read remote URLs and creates no account or model download.

```sh
python3 shortforge.py suggest transcript.srt --model YOUR_LOCAL_MODEL --json
```

Review suggestions before rendering. The model ranks a sample of up to
24 windows, not the whole raw video; this is not visual highlight detection.
The command returns fewer clips if suitable ranges are unavailable or overlap.

## Export choices

- Default: 720×1280, padded to retain the full frame. `--size 1080` exports 1080×1920.
- `--layout crop` fills the frame with a center crop; it does not track faces.
- `--srt` clips and retimes captions for the selected range. Without it, no
  captions are added. Cuts follow the source's frame granularity.
- An existing output is never overwritten. On drives without hard links, the
  file is copied into place after encoding; wait for the command to finish
  before opening it.
- The prototype is a CLI; there is no timeline editor, built-in transcription
  or auto-upload.
- Examples and tests use synthetic assets only.

## Support

If this project saves you time, you can [buy me a coffee](https://buymeacoffee.com/aurorauap).

## License

[MIT](LICENSE).
