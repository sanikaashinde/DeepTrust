
from datasets import load_dataset, Audio
from pathlib import Path
from io import BytesIO
import soundfile as sf
import numpy as np
import time

BASE = Path("data/raw/audio")
REAL = BASE / "real"
FAKE = BASE / "fake"

REAL.mkdir(parents=True, exist_ok=True)
FAKE.mkdir(parents=True, exist_ok=True)

LIMIT = 500
MAX_RETRIES = 10


def file_count(folder):
    return len(list(folder.glob("*.wav")))


def next_index(folder):
    indexes = []
    for f in folder.glob("*.wav"):
        try:
            indexes.append(int(f.stem.split("_")[-1]))
        except ValueError:
            pass
    return max(indexes, default=-1) + 1


for attempt in range(1, MAX_RETRIES + 1):
    real_saved = file_count(REAL)
    fake_saved = file_count(FAKE)

    print(f"\nAttempt {attempt}/{MAX_RETRIES}")
    print(f"Existing Real: {real_saved}")
    print(f"Existing Fake: {fake_saved}")

    if real_saved >= LIMIT and fake_saved >= LIMIT:
        break

    # Restart झाल्यावर आधीचे samples skip करायचे
    skip = {
        "real": real_saved,
        "fake": fake_saved
    }
    seen = {"real": 0, "fake": 0}

    real_index = next_index(REAL)
    fake_index = next_index(FAKE)

    try:
        ds = load_dataset(
            "SpeechAntiSpoofingBenchmarks/CD-ADD",
            split="test",
            streaming=True
        )

        ds = ds.cast_column("audio", Audio(decode=False))

        for row in ds:
            label = row["label"]

            if label in (0, "bonafide"):
                category = "real"
                folder = REAL
            elif label in (1, "spoof"):
                category = "fake"
                folder = FAKE
            else:
                continue

            if file_count(folder) >= LIMIT:
                continue

            seen[category] += 1

            # Already downloaded samples skip
            if seen[category] <= skip[category]:
                continue

            audio = row["audio"]
            raw = audio.get("bytes")

            if raw is not None:
                data, sr = sf.read(
                    BytesIO(raw),
                    dtype="float32"
                )
            elif audio.get("path"):
                data, sr = sf.read(
                    audio["path"],
                    dtype="float32"
                )
            else:
                continue

            if data.size == 0:
                continue

            if data.ndim == 2:
                data = np.mean(data, axis=1)

            if category == "real":
                filename = REAL / f"real_{real_index}.wav"
                real_index += 1
            else:
                filename = FAKE / f"fake_{fake_index}.wav"
                fake_index += 1

            sf.write(filename, data, sr)

            if (file_count(REAL) + file_count(FAKE)) % 25 == 0:
                print(
                    f"Real: {file_count(REAL)} | "
                    f"Fake: {file_count(FAKE)}"
                )

            if file_count(REAL) >= LIMIT and file_count(FAKE) >= LIMIT:
                break

        if file_count(REAL) >= LIMIT and file_count(FAKE) >= LIMIT:
            break

    except Exception as e:
        print("\nDownload interrupted:", str(e))
        if attempt < MAX_RETRIES:
            print("Retrying in 10 seconds...")
            time.sleep(10)

print("\n========== FINAL AUDIO DATASET ==========")
print("Real:", file_count(REAL))
print("Fake:", file_count(FAKE))
print("Total:", file_count(REAL) + file_count(FAKE))
