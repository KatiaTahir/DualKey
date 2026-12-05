"""Build fake camera/mic files for Chrome's --use-file-for-fake-video-capture / --use-file-for-fake-audio-capture.
Usage: python make_fake_media.py <clip.mp4> <out_dir>
Writes face.mjpeg (960x540, 25 fps, face centred on a blurred backdrop) and voice.wav (16 kHz mono 16-bit)."""
import sys, os, io, wave
import av
from PIL import Image, ImageFilter, ImageDraw

src, out = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "normal"  # normal | two | dark
os.makedirs(out, exist_ok=True)
c = av.open(src)
with open(os.path.join(out, {"normal": "face", "two": "two", "dark": "dark"}[mode] + ".mjpeg"), "wb") as f:
    for fr in c.decode(video=0):
        im = fr.to_image().convert("RGB")
        bg = im.resize((960, 960)).crop((0, 210, 960, 750)).filter(ImageFilter.GaussianBlur(24))
        bg = Image.eval(bg, lambda v: int(v * .6))
        if mode == "two":
            f2 = im.resize((300, 300), Image.LANCZOS); bg.paste(f2, (120, 120)); bg.paste(f2.transpose(Image.FLIP_LEFT_RIGHT), (540, 120))
        else:
            m = Image.new("L", (420, 420), 0); ImageDraw.Draw(m).ellipse((30, 10, 390, 410), fill=255)
            bg.paste(im.resize((420, 420), Image.LANCZOS), (270, 60), m.filter(ImageFilter.GaussianBlur(28)))
        if mode == "dark":
            bg = Image.eval(bg, lambda v: int(v * .1))
        b = io.BytesIO(); bg.save(b, "JPEG", quality=88); f.write(b.getvalue())
c.close()
c = av.open(src)
res = av.AudioResampler(format="s16", layout="mono", rate=16000)
pcm = bytearray()
for fr in c.decode(audio=0):
    for r in res.resample(fr): pcm += bytes(r.planes[0])[: r.samples * 2]
with wave.open(os.path.join(out, "voice.wav"), "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(bytes(pcm))
print("ok", mode, len(pcm) / 32000, "s")
