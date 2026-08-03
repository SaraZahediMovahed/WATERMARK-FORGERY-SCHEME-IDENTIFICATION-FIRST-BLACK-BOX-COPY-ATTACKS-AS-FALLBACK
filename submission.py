import os
import sys
import requests
from pathlib import Path


BASE_URL = "http://34.63.153.158"  # donot change

_key_file = Path(__file__).resolve().parent / "API_KEY.txt"
API_KEY = _key_file.read_text(encoding="utf-8").strip() if _key_file.is_file() else "API_KEY.txt not found"

TASK_ID = "22-forging-task"  # donot change

FILE_PATH = Path("outputs/forged.zip")

SUBMIT = True  # set to True to enable submission


def die(msg):
    print(f"{msg}", file=sys.stderr)
    sys.exit(1)


if not SUBMIT:
    print("SUBMIT=False. Set SUBMIT=True to enable submission.")
    print(f"Candidate zip: {FILE_PATH.resolve()}")
    sys.exit(0)

if API_KEY == "YOUR_API_KEY_HERE":
    die("API key not found. Put your team key in API_KEY.txt")

OUTPUT_FILE = FILE_PATH

if not os.path.isfile(FILE_PATH):
    die(f"File not found: {FILE_PATH}")

try:
    with open(FILE_PATH, "rb") as f:
        files = {
            "file": (OUTPUT_FILE.name, f, "zip"),
        }
        resp = requests.post(
            f"{BASE_URL}/submit/{TASK_ID}",
            headers={"X-API-Key": API_KEY},
            files=files,
            # timeout=(50, 300),
        )
    try:
        body = resp.json()
    except Exception:
        body = {"raw_text": resp.text}

    if resp.status_code == 413:
        die("Upload rejected: file too large (HTTP 413). Reduce size and try again.")

    resp.raise_for_status()

    submission_id = body.get("submission_id")
    print("Successfully submitted.")
    print("Server response:", body)
    if submission_id:
        print(f"Submission ID: {submission_id}")

except requests.exceptions.RequestException as e:
    detail = getattr(e, "response", None)
    print(f"Submission error: {e}")
    if detail is not None:
        try:
            print("Server response:", detail.json())
        except Exception:
            print("Server response (text):", detail.text)
    sys.exit(1)
