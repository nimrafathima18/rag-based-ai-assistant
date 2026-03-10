# How to use this RAG AI teaching assistant on your own data

## Step 1 - Collect your Videos
Move all your video files to the `videos` folder.

## Step 2 - Convert to mp3
Convert all the video files to mp3 by running `video_to_mp3`.

## Step 3 - Convert mp3 to json
Convert all the mp3 files to JSON by running `mp3_to_json`.

## Step 4 - Convert the json files to Vectors
Use the file `preprocess_json` to convert the JSON files to a dataframe with embeddings and save it as a `joblib` pickle file.

## Step 5 - Prompt generation and feeding to LLM
Read the `joblib` file and load it into memory. Then create a relevant prompt using the retrieved subtitle chunks and send it to the LLM to generate the final answer.
