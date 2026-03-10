 

# import os
# import whisper
# import json

# model = whisper.load_model("large-v2")

# audios = os.listdir("audios")

# for audio in audios:

#     if "_" not in audio:
#         continue

#     number, title = audio.split("_", 1)
#     title = title.replace(".mp3", "").replace(",","").replace("&","and") 

#     print(number, title)

#     result = model.transcribe(
#         audio=f"audios/{audio}",
#         language="hi",
#         task="translate",
#         word_timestamps=False
#     )

#     chunks = []

#     for segment in result["segments"]:
#         chunks.append({
#             "number": number,
#             "title": title,
#             "start": segment["start"],
#             "end": segment["end"],
#             "text": segment["text"]
#         })

#     chunks_with_metadata = {
#         "chunks": chunks,
#         "text": result["text"]
#     }

#     with open(f"json/{audio}.json", "w") as f:
#         json.dump(chunks_with_metadata, f, indent=4)

import os
import whisper
import json

os.makedirs("jsons", exist_ok=True)

model = whisper.load_model("base")

audios = os.listdir("audios")

for audio in audios:

    if "_" not in audio:
        continue

    number, title = audio.split("_", 1)
    title = title.replace(".mp3", "").replace(",", "").replace("&", "and")

    print("Processing:", title)

    result = model.transcribe(
        audio=f"audios/{audio}",
        language="hi",
        task="translate",
        word_timestamps=False
    )

    chunks = []

    for segment in result["segments"]:
        chunks.append({
            "number": number,
            "title": title,
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"]
        })

    chunks_with_metadata = {
        "chunks": chunks,
        "text": result["text"]
    }

    with open(f"jsons/{title}.json", "w") as f:
        json.dump(chunks_with_metadata, f, indent=4)