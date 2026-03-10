import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import requests
import numpy as np
import joblib
import json

def create_embedding(text_list):
    r=requests.post("http://localhost:11434/api/embed",json={
                "model":"bge-m3",
                "input":text_list
    })
    
    embedding=r.json()["embeddings"]
    return embedding

def inference(prompt):
    r=requests.post("http://localhost:11434/api/generate",json={
                # "model":"deepseek-r1",
                "model":"llama3.2",
                "prompt":prompt,
                "stream":False
    })

    response=r.json()
    print(response)

    return response

df=joblib.load('embeddings.joblib')

incoming_query=input("Ask a Question: ")
question_embedding=create_embedding([incoming_query])

#Find similarities of question embedding with other embeddings 
embeddings=np.array(df['embedding'].tolist())
question_embedding=np.array(question_embedding).reshape(1,-1)
similarities=cosine_similarity(embeddings,question_embedding).flatten()
# print(similarities)
top_results=similarities.argsort()[-5:][::-1]
# max_indx=similarities.argsort()[::-1][0:3]
# print(max_indx)
new_df=df.loc[top_results]
# print(new_df)
# print(new_df[["title","number","text"]])

prompt=f''' I am teaching web development in my sigma web development course. Here 
are video subtitle chunks containing video title,video number,start time in second,
end time in seconds, the text at that time:

{new_df[["title","number","start","end","text"]].to_json(orient="records")}
------------------------------

"{incoming_query}"
User asked this question related to the video chunks, you have to answer in a human way
(dont mention the above format ,its just for you)where and how much content is taught 
where (in which vedio and at what timestamp) and guide the user to that particular video.
If the user asks unreal question,tell him that you can answer questions related to course'''


with open("prompt.txt","w") as f:
    f.write(prompt)

response=inference(prompt)["response"]
print(response)


with open("response.txt","w") as f:
    f.write(response)


# # for index,item in new_df.iterrows():
# #     print(index,item["title"],item["number"],item["text"],item["start"],item["end"])

