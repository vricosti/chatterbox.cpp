#!/usr/bin/env python3
"""Make the default voices archive of a release: one Chatterbox voice profile
(.cbv) per entry of scripts/default-voices.json, with a manifest and the
credits the recordings' licences require.

    python3 scripts/make-default-voices.py --server path/to/chatterbox-server \\
        --model chatterbox-t3-mtl-q4_0.gguf --s3gen chatterbox-s3gen-mtl-q4_0.gguf \\
        --version v0.1.0 [--out dist] [--gpu-samples]

Steps, all under <out>/default-voices-work/ (kept, so a second run downloads
nothing):
1. fetch each reference recording as its entry says and check its SHA-256
   (a direct URL, a row of a dataset through the Hub's rows API, or a member
   of a FLEURS archive, read from the stream up to that member);
2. write a 16-bit copy of the recordings stored as 32-bit float;
3. start the server on the CPU and bake each profile (POST /v1/voices);
4. speak one sentence with each voice in its language, into
   <out>/default-voices-samples/: the only check of quality is to listen;
5. write <out>/default-voices/ (the profiles, manifest.json, ATTRIBUTION.md)
   and <out>/chatterbox-cpp-default-voices-<version>.zip.

No audio goes into the archive. Standard library only.
"""
import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
import tarfile
import time
import urllib.request
import wave
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = {"repo": "vricosti/chatterbox-multilingual-gguf"}

SAMPLE_TEXT = {
    "de": "Guten Tag, ich bin eine der Standardstimmen. Schön, Sie kennenzulernen.",
    "en": "Hello, I am one of the default voices. It is nice to meet you.",
    "es": "Hola, soy una de las voces predeterminadas. Encantada de conocerte.",
    "fr": "Bonjour, je suis l'une des voix par défaut. Ravie de vous rencontrer.",
    "it": "Buongiorno, sono una delle voci predefinite. Piacere di conoscerti.",
    "ja": "こんにちは、私は標準の声の一つです。お会いできて嬉しいです。",
    "ko": "안녕하세요, 저는 기본 음성 중 하나입니다. 만나서 반갑습니다.",
    "nl": "Hallo, ik ben een van de standaardstemmen. Leuk je te ontmoeten.",
    "pt": "Olá, eu sou uma das vozes padrão. Prazer em conhecê-lo.",
    "zh": "你好，我是默认声音之一。很高兴认识你。",
}

ZONOS_CHANGE = "Changes: speaker embedding computed for ZONOS3-Mini."
CHANGE = "Changes: voice profile computed for Chatterbox."


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def open_url(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8"}))


def fetch(source: dict, target: Path) -> None:
    url = source["url"]
    part = target.with_name(target.name + ".part")
    if m := re.match(r"\S+/datasets/(\S+) \(revision (\w+), config (\w+), split (\w+), row (\d+);", url):
        dataset, revision, config, split, row = m.groups()
        api = (f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}"
               f"&split={split}&offset={row}&length=1&revision={revision}")
        with open_url(api) as r:
            src = json.load(r)["rows"][0]["row"]["audio"][0]["src"]
        with open_url(src) as r:
            part.write_bytes(r.read())
    elif m := re.match(r"(\S+\.tar\.gz) \(member (\S+);", url):
        with open_url(m.group(1)) as r, tarfile.open(fileobj=r, mode="r|gz") as archive:
            for member in archive:
                if Path(member.name).name == m.group(2):
                    part.write_bytes(archive.extractfile(member).read())
                    break
            else:
                sys.exit(f"{m.group(2)} is not in {m.group(1)}")
    else:
        with open_url(url) as r:
            part.write_bytes(r.read())
    part.replace(target)


def pcm16_copy(src: Path, dst: Path) -> None:
    """The recording as 16-bit PCM: a copy, or a conversion of 32-bit float
    (what the server's reference reader is given by the app)."""
    data = src.read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        sys.exit(f"{src} is not a WAV file")
    pos, fmt, samples = 12, None, None
    while pos + 8 <= len(data):
        tag, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if tag == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif tag == b"data":
            samples = body
        pos += 8 + size + (size & 1)
    if fmt is None or samples is None:
        sys.exit(f"{src}: no fmt or data chunk")
    code, channels, rate, _, _, bits = fmt
    if code == 1 and bits == 16:
        dst.write_bytes(data)
        return
    if code != 3 or bits != 32:
        sys.exit(f"{src}: unsupported WAV encoding (format {code}, {bits} bits)")
    n = len(samples) // 4
    floats = struct.unpack(f"<{n}f", samples[:n * 4])
    # Halves round away from zero, as macOS's afconvert does: the published
    # v0.1.0 profiles were made from its output, and this gives the same bytes.
    ints = [max(-32768, min(32767, int(math.copysign(math.floor(abs(x) * 32768.0 + 0.5), x)))) for x in floats]
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f"<{n}h", *ints))


class Server:
    def __init__(self, args, port: int, gpu: bool, log: Path):
        self.url = f"http://127.0.0.1:{port}"
        self.log = log.open("w")
        self.process = subprocess.Popen(
            [args.server, "--model", args.model, "--s3gen-gguf", args.s3gen,
             "--port", str(port), "--gpu" if gpu else "--cpu"],
            stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(600):
            if self.process.poll() is not None:
                sys.exit(f"the server stopped: see {log}")
            try:
                open_url(self.url + "/v1/health").read()
                return
            except OSError:
                time.sleep(0.5)
        sys.exit("the server did not become ready")

    def post(self, route: str, body: dict) -> bytes:
        request = urllib.request.Request(self.url + route, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as r:
            return r.read()

    def stop(self):
        self.process.kill()
        self.process.wait()
        self.log.close()


def describe(path: Path) -> str:
    with wave.open(str(path)) as w:
        n, rate = w.getnframes(), w.getframerate()
        d = struct.unpack(f"<{n}h", w.readframes(n))
    rms = math.sqrt(sum(x * x for x in d) / max(1, n)) / 32768
    return f"{n / rate:.1f} s, rms {rms:.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--s3gen", required=True)
    ap.add_argument("--version", required=True, help="the release tag, e.g. v0.1.0")
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--gpu-samples", action="store_true", help="speak the samples on the GPU (faster)")
    args = ap.parse_args()

    voices = json.loads((ROOT / "scripts" / "default-voices.json").read_text(encoding="utf-8"))["voices"]
    work = args.out / "default-voices-work"
    final = args.out / "default-voices"
    samples = args.out / "default-voices-samples"
    for d in (work / "ref", work / "pcm", final, samples):
        d.mkdir(parents=True, exist_ok=True)
    for old in list(final.iterdir()):
        old.unlink()

    for v in voices:
        ref = work / "ref" / (v["id"] + ".wav")
        if not ref.exists():
            print(f"fetching {v['id']}", flush=True)
            fetch(v["source"], ref)
        if sha256(ref) != v["source"]["referenceSha256"]:
            sys.exit(f"{ref} is not the recorded reference (SHA-256 differs)")
        pcm16_copy(ref, work / "pcm" / (v["id"] + ".wav"))

    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()

    server = Server(args, 18510, False, work / "bake.log")
    try:
        for v in voices:
            target = final / (v["id"] + ".cbv")
            server.post("/v1/voices", {"reference_audio": str((work / "pcm" / (v["id"] + ".wav")).resolve()),
                                       "voice_file": str(target.resolve())})
            print(f"{v['id']}: {target.stat().st_size} bytes", flush=True)
    finally:
        server.stop()

    server = Server(args, 18511, args.gpu_samples, work / "samples.log")
    try:
        for v in voices:
            wav = samples / (v["id"] + ".wav")
            wav.write_bytes(server.post("/v1/generate", {
                "text": SAMPLE_TEXT[v["language"]], "language": v["language"], "seed": 42,
                "voice_file": str((final / (v["id"] + ".cbv")).resolve())}))
            print(f"{v['id']} sample: {describe(wav)}", flush=True)
    finally:
        server.stop()

    entries, credits = [], []
    for v in voices:
        cbv = final / (v["id"] + ".cbv")
        source = dict(v["source"])
        source["attribution"] = source["attribution"].replace(ZONOS_CHANGE, CHANGE)
        entries.append({"id": v["id"], "name": v["name"], "language": v["language"], "gender": v["gender"],
                        "file": cbv.name, "size": cbv.stat().st_size, "sha256": sha256(cbv), "source": source})
        credits.append(f"## {v['name']} (`{v['id']}`)\n\n- {source['attribution']}\n"
                       f"- Licence: {source['licence']} — {source['licenceUrl']}\n- Source: {source['url']}\n"
                       f"- Reference SHA-256: `{source['referenceSha256']}`\n"
                       f"- Voice file SHA-256: `{entries[-1]['sha256']}`\n")
    manifest = {
        "format": "chatterbox.cpp voice file (.cbv), for the voice_file field of chatterbox-server",
        "madeWith": {"repo": "https://github.com/vricosti/chatterbox.cpp", "tag": args.version, "commit": commit,
                     "backend": "cpu",
                     "weights": dict(WEIGHTS, files=[Path(args.model).name, Path(args.s3gen).name])},
        "voices": entries,
    }
    (final / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (final / "ATTRIBUTION.md").write_text(f"""# Credits for the Chatterbox default voices

Each default voice is a Chatterbox voice profile (`.cbv`: the conditioning
tensors chatterbox-server computes from a reference) made from one short
recording; no audio is shipped. CC BY 4.0 requires the credit, a link to
the licence and an indication of changes (the change: a voice profile was
computed for Chatterbox). CC0 requires nothing; the credit is given as
courtesy.

Each recording was fetched from its source and checked against the
SHA-256 below. Profiles computed on the CPU by chatterbox-server
{args.version}. Each voice spoke one sentence in its language; listening
to those samples is the only check of quality.

""" + "\n".join(credits), encoding="utf-8")

    archive = args.out / f"chatterbox-cpp-default-voices-{args.version}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(final.iterdir()):
            z.write(f, f.name)
    print(f"{archive}  {archive.stat().st_size} bytes  sha256 {sha256(archive)}")


if __name__ == "__main__":
    main()
