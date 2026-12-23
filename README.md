# code-video

![letters from the opening](docs/letters.png)

This script redraws a video using the text of its own source code. If you pause and zoom in on the person, what you're reading is `code_video_max.py`.

It's the code behind my reel on [@ojasgotbugs](https://www.instagram.com/ojasgotbugs).

## Running it

You need Python 3.10 or newer.

```bash
git clone https://github.com/ojassrivastava-tech/code-video.git
cd code-video
pip install -r requirements.txt
python code_video_max.py input.mp4 output.mp4
```

That gives you a 1920x1080 video. For a vertical one, add `--phone`:

```bash
python code_video_max.py input.mp4 output.mp4 --phone
```

There's no sample video here, so bring your own. The first run downloads a small model that finds people in the frame. After that it works offline.

It is slow. A 30 second clip takes around 10 minutes on my laptop, so try it on 3 or 4 seconds first. Keep clips under a minute or so, since the whole thing is analysed before rendering starts.

## What works well

Clips with one person, close to the camera, in decent light. Someone far away only gets a handful of letters, and if there's nobody in the shot you'll just see a dark background. Fast hands in front of the face can confuse the cutout for a few frames.

## How it works

The script goes through the clip once to find the cuts, the face, the person and the bass hits. Then it renders each frame:

- the source file is drawn as one long page of text that scrolls slowly
- the video shows through the letters, but only where the person is
- the background is blurred and darkened
- cuts get a zoom and a colour split, and bass hits make the letters glow

In the first second the letters start scattered and fly into place. That part is `fly_in()`, and it's the most fun one to mess with.

## Things to change

These are near the top of the file:

| Name | What it does |
|---|---|
| `CW`, `CH` | size of one letter in pixels, smaller means more detail |
| `SCROLL` | how fast the code moves |
| `ASSEMBLE` | how many frames the opening takes |
| `ICE` | colour of the flying letters and the edge light (blue, green, red order) |

Since the video is made from the file itself, anything you change in the code also shows up in the picture.

## If something breaks

- `python` not found on Windows: use `py` instead, and `py -m pip install -r requirements.txt`
- laptop freezing or running out of memory: add `--workers 2`

If you make something with it, tag me. I'd like to see it.

## License

MIT. Use it however you like, just keep the license file with it.
