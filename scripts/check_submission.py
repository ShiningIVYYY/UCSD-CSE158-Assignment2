"""Pre-submission check, mirroring the autograder checks in the assignment PDF.

Usage (from the repo root):
    python scripts/check_submission.py                  # checks workbook.html and video_url.txt
    python scripts/check_submission.py --skip-video     # only the workbook

The video check needs `requests` and `python-magic` (pip install requests python-magic;
on macOS also `brew install libmagic`).
"""
import sys


def check_workbook(path="workbook.html"):
    with open(path, "r", encoding="utf-8") as f:
        t = f.read()
    if not t.startswith("<!DOCTYPE html>"):
        raise SystemExit(f"FAIL: {path} does not start with '<!DOCTYPE html>' - export with nbconvert, "
                         "do not just rename the file")
    if "TODO" in t:
        print(f"WARNING: {path} still contains 'TODO' placeholders")
    print(f"OK: {path} is an HTML export ({len(t)/1e6:.1f} MB)")


def check_video(url_file="video_url.txt"):
    import requests
    import magic
    url = open(url_file).read().strip()
    if "youtube" in url or "youtu.be" in url:
        print("YouTube link - no further checks; make sure it is viewable by anyone with the link")
        return
    if "id=" in url:
        fid = url.split("id=")[1].split("/")[0]
    elif "/d/" in url:
        fid = url.split("/d/")[1].split("/")[0]
    else:
        raise SystemExit("FAIL: could not find a Google Drive file id in " + url)
    u = "https://drive.google.com/uc?export=download&id=" + fid
    r = requests.get(u, stream=True)
    chunk = next(r.iter_content(chunk_size=1024 * 1024))
    if len(chunk) < 1024 * 1024:
        text = chunk.decode("utf8", errors="ignore")
        if "Virus scan warning" in text:
            uuid = text.split('uuid" value="')[1].split('"')[0]
            u = (f"https://drive.usercontent.google.com/download?id={fid}"
                 f"&export=download&confirm=t&uuid={uuid}")
            r = requests.get(u, stream=True)
            chunk = next(r.iter_content(chunk_size=1024 * 1024))
        else:
            raise SystemExit("FAIL: downloaded < 1 MB - is sharing set to 'Anyone with the link'?")
    mime = magic.Magic(mime=True).from_buffer(chunk)
    if "video/mp4" not in mime:
        raise SystemExit(f"FAIL: video is {mime}, not video/mp4")
    print("OK: video is downloadable and is an mp4")


if __name__ == "__main__":
    check_workbook()
    if "--skip-video" not in sys.argv:
        check_video()
